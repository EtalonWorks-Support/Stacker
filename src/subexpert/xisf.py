# Copyright 2026 EtalonWorks LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""XISF 1.0 images, read and written from the published specification
(https://pixinsight.com/doc/docs/XISF-1.0-spec/XISF-1.0-spec.html).

Reading takes the first image of a monolithic file and states its metadata as a FITS header, so that the rest of the
tool need not know which format a frame came in. Writing gives one uncompressed image with the same header. The file
read is untrusted: every length and offset is checked against the file and the image's own size before it is used,
nothing outside the file is opened, and a document type declaration is refused."""

import base64
import hashlib
import math
import re
import struct
import sys
import warnings
import zlib
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree
from xml.sax.saxutils import escape, quoteattr

import numpy as np
from astropy.io import fits

from . import __version__
from .names import COMMAND

_SIGNATURE = b"XISF0100"
_NAMESPACE = "http://www.pixinsight.com/xisf"
_MAX_HEADER = 16 << 20     # bytes of XML; a header with a large astrometric solution is some hundred kilobytes
_MAX_SUBBLOCKS = 4096
_MAX_PIXELS = 1 << 30      # bytes of one image unpacked from a compressed or embedded block; else the file bounds it
_ALIGN = 4096
_FORMATS = {"UInt8": ("u1", 8), "UInt16": ("u2", 16), "UInt32": ("u4", 32),
            "Float32": ("f4", -32), "Float64": ("f8", -64)}
_CHECKSUMS = {"sha-1": "sha1", "sha1": "sha1", "sha-256": "sha256", "sha256": "sha256", "sha-512": "sha512",
              "sha512": "sha512", "sha3-256": "sha3_256", "sha3-512": "sha3_512"}
_KEYWORD = re.compile(r"[A-Z0-9_-]{1,64}")
_STRUCTURAL = re.compile(r"SIMPLE|BITPIX|NAXIS\d*|EXTEND|BZERO|BSCALE|BLANK|PCOUNT|GCOUNT|END|CHECKSUM|DATASUM|"
                         r"CONTINUE|HIERARCH|XTENSION|TFIELDS|GROUPS")
_IMAGE_TYPES = ("Bias", "Dark", "Flat", "Light", "MasterBias", "MasterDark", "MasterFlat", "MasterLight")
# XISF property -> FITS keyword, used where a file states the fact only as a property
_PROPERTIES = (("Instrument:FrameExposureTime", "EXPOSURE", float), ("Instrument:ExposureTime", "EXPOSURE", float),
               ("Instrument:Filter:Name", "FILTER", str), ("Observation:Object:Name", "OBJECT", str),
               ("Observation:Time:Start", "DATE-OBS", str), ("Instrument:Sensor:Temperature", "CCD-TEMP", float),
               ("Instrument:Camera:XBinning", "XBINNING", int), ("Instrument:Camera:YBinning", "YBINNING", int))


class XisfError(OSError):
    """A file that is not XISF this tool can read."""


def read_header(path) -> fits.Header:
    """The first image's metadata as a FITS header, without reading its pixels."""
    with open(path, "rb") as file:
        image, _, _ = _open(file, path)
        return _fits_header(image, *_shape(image, path), path)


def read(path) -> tuple[np.ndarray, fits.Header]:
    """``(pixels, header)`` of the first image. Integer pixels are as stored; floating point pixels are brought from
    the file's stated bounds to 0 to 1. One channel gives a 2D array, more give (channel, row, column)."""
    with open(path, "rb") as file:
        image, after_header, size = _open(file, path)
        dtype, width, height, channels = _shape(image, path)
        header = _fits_header(image, dtype, width, height, channels, path)
        bounds = _bounds(image, dtype, path)
        order = {"little": "<", "big": ">"}.get(image.get("byteOrder", "little"))
        if order is None:
            raise XisfError(f"{path}: unknown byte order")
        raw = _block(file, image, width * height * channels * dtype.itemsize, after_header, size, path)
    pixels = np.frombuffer(raw, dtype.newbyteorder(order))
    if not pixels.flags.writeable or order != ("<" if sys.byteorder == "little" else ">"):
        pixels = pixels.astype(dtype)  # the caller's own, in this machine's order
    else:
        pixels = pixels.view(dtype)
    storage = image.get("pixelStorage", "Planar")
    if storage == "Planar":
        pixels = pixels.reshape(channels, height, width)
    elif storage == "Normal":
        pixels = pixels.reshape(height, width, channels).transpose(2, 0, 1).copy()
    else:
        raise XisfError(f"{path}: unknown pixel storage")
    if bounds not in (None, (0.0, 1.0)):
        low, high = bounds
        pixels -= dtype.type(low)
        pixels /= dtype.type(high - low)
    return (pixels[0] if channels == 1 else pixels), header


def _open(file, path):
    """``(first Image element, offset where attachments may start, file size)``."""
    size = file.seek(0, 2)
    file.seek(0)
    start = file.read(16)
    if len(start) < 16 or start[:8] != _SIGNATURE:
        raise XisfError(f"{path}: not an XISF file")
    length = struct.unpack("<I", start[8:12])[0]
    if not 0 < length <= min(_MAX_HEADER, size - 16):
        raise XisfError(f"{path}: the header length does not fit the file")
    try:
        text = file.read(length).rstrip(b"\0").decode("utf-8")
        if "\0" in text or "<!DOCTYPE" in text or "<!ENTITY" in text:
            raise XisfError(f"{path}: the header is not plain UTF-8 XML without a document type")
        end = text.rfind("</xisf>")  # a signature may follow the root element
        parser = ElementTree.XMLParser(encoding="utf-8")
        parser.feed((text[:end + 7] if end >= 0 else text).encode())
        root = parser.close()
    except (UnicodeDecodeError, ElementTree.ParseError) as error:
        raise XisfError(f"{path}: the header is not well-formed XML ({error})") from error
    if _name(root) != "xisf" or root.get("version") != "1.0":
        raise XisfError(f"{path}: not an XISF 1.0 header")
    image = next((child for child in root if _name(child) == "Image"), None)
    if image is None:
        raise XisfError(f"{path}: holds no image")
    return image, 16 + length, size


def _name(element) -> str:
    return element.tag.rpartition("}")[2]


def _shape(image, path):
    name = image.get("sampleFormat", "")
    if name not in _FORMATS:
        raise XisfError(f"{path}: sample format {name!r} is not supported")
    parts = image.get("geometry", "").split(":")
    if len(parts) != 3 or not all(re.fullmatch(r"[0-9]{1,9}", p) and int(p) > 0 for p in parts):
        raise XisfError(f"{path}: only two-dimensional images are supported, not geometry {image.get('geometry')!r}")
    width, height, channels = map(int, parts)
    dtype = np.dtype(_FORMATS[name][0])
    return dtype, width, height, channels


def _bounds(image, dtype, path):
    if dtype.kind != "f":
        return None
    try:
        low, high = map(float, image.get("bounds", "").split(":"))
    except ValueError:
        raise XisfError(f"{path}: a floating point image without readable bounds") from None
    if not (abs(low) < 1e30 and abs(high) < 1e30 and high - low > 1e-30):  # NaN fails too; float32 holds these
        raise XisfError(f"{path}: the image's bounds are not a range")
    return low, high


def _numbers(text: str, count: int, path) -> list[int]:
    parts = text.split(":") if count > 1 else [text]
    if len(parts) != count or not all(re.fullmatch(r"[0-9]{1,18}", p) for p in parts):
        raise XisfError(f"{path}: unreadable number in {text!r}")
    return [int(p) for p in parts]


def _block(file, image, expected: int, after_header: int, size: int, path) -> bytes | bytearray | memoryview:
    """The image's pixels as ``expected`` bytes: found, checked against any checksum, and unpacked."""
    location, holder = image.get("location", ""), image
    packed = image.get("compression") is not None or not location.startswith("attachment:")
    if expected > (_MAX_PIXELS if packed else size):
        raise XisfError(f"{path}: the image is too large")
    if location.startswith("attachment:"):
        position, stored_size = _numbers(location.removeprefix("attachment:"), 2, path)
        if position < after_header or position + stored_size > size or stored_size > expected + (1 << 20):
            raise XisfError(f"{path}: the pixel block does not fit the file and the image")
        file.seek(position)
        stored = bytearray(stored_size)
        if file.readinto(stored) != stored_size:
            raise XisfError(f"{path}: the pixel block is cut short")
    elif location == "embedded":
        holder = next((child for child in image if _name(child) == "Data"), None)
        encoding = None if holder is None else holder.get("encoding")
        try:
            text = "".join((holder.text or "").split())
            stored = {"base64": lambda: base64.b64decode(text, validate=True),
                      "hex": lambda: bytes.fromhex(text)}[encoding]()
        except (AttributeError, KeyError, ValueError):
            raise XisfError(f"{path}: the embedded pixels cannot be decoded") from None
    elif location.startswith("inline:"):
        raise XisfError(f"{path}: an image may not hold its pixels inline")
    else:
        raise XisfError(f"{path}: pixels kept outside the file are not read (location {location[:40]!r})")

    checksum = holder.get("checksum", image.get("checksum"))
    if checksum is not None:
        algorithm, _, digest = checksum.partition(":")
        if algorithm not in _CHECKSUMS:
            raise XisfError(f"{path}: unknown checksum algorithm {algorithm!r}")
        if hashlib.new(_CHECKSUMS[algorithm], stored).hexdigest() != digest.lower():
            raise XisfError(f"{path}: the checksum does not match; the file is damaged")

    compression = holder.get("compression", image.get("compression"))
    if compression is not None:
        stored = _unpack(stored, compression, holder.get("subblocks", image.get("subblocks")), expected, path)
    if len(stored) != expected:
        raise XisfError(f"{path}: the pixel block is not the size of the image")
    return stored


def _unpack(stored, compression: str, subblocks, expected: int, path):
    codec, _, rest = compression.partition(":")
    shuffled, codec = codec.endswith("+sh"), codec.removesuffix("+sh")
    if codec not in ("zlib", "lz4", "lz4hc", "zstd"):
        raise XisfError(f"{path}: unknown compression {codec!r}")
    numbers = _numbers(rest, 2 if shuffled else 1, path)
    if numbers[0] != expected or (shuffled and not 0 < numbers[1] <= 16):
        raise XisfError(f"{path}: the compression does not match the image")
    if subblocks is not None and subblocks.count(":") >= _MAX_SUBBLOCKS:
        raise XisfError(f"{path}: too many subblocks")
    pairs = ([(len(stored), expected)] if subblocks is None
             else [_numbers(part.replace(",", ":"), 2, path) for part in subblocks.split(":")])
    if not all(c and u for c, u in pairs):
        raise XisfError(f"{path}: an empty subblock")
    if sum(c for c, _ in pairs) != len(stored) or sum(u for _, u in pairs) != expected:
        raise XisfError(f"{path}: the subblocks do not add up")
    plain, at, out = bytearray(expected) if len(pairs) > 1 else None, 0, 0
    whole = memoryview(stored)
    for packed_size, plain_size in pairs:
        part = whole[at:at + packed_size]
        at += packed_size
        try:
            made = _decompress(codec, part, plain_size)
            if len(made) != plain_size:
                raise ValueError("a subblock does not unpack to its stated size")
        except Exception as error:  # each library has its own
            if packed_size != plain_size:
                raise XisfError(f"{path}: the pixels cannot be decompressed ({error})") from error
            made = part  # kept as it was: compressing gained nothing
        if plain is None:
            plain = made  # the whole block: no copy of it is needed
        else:
            plain[out:out + plain_size] = made
        out += plain_size
        del made  # as large as the image: not to be held beside its unshuffled copy
    return _unshuffle(plain, numbers[1]) if shuffled else plain


def _decompress(codec: str, part: bytes, size: int) -> bytes:
    """At most one byte more than ``size`` comes out, whatever ``part`` says of itself."""
    if codec == "zlib":
        engine = zlib.decompressobj()
        made = engine.decompress(part, size + 1)
        if not engine.eof:
            raise ValueError("the zlib data does not end where stated")
        return made
    if codec in ("lz4", "lz4hc"):
        import lz4.block
        return lz4.block.decompress(part, uncompressed_size=size)
    import zstandard
    with zstandard.ZstdDecompressor(max_window_size=1 << 27).stream_reader(part) as reader:
        made = bytearray()
        while len(made) <= size and (more := reader.read(size + 1 - len(made))):
            made += more
        return bytes(made)


def _unshuffle(data, item: int) -> bytearray:
    whole = len(data) // item * item
    out = bytearray(data)  # its bytes past the last whole item stay where they are
    shuffled = np.frombuffer(data, np.uint8, whole).reshape(item, -1)
    np.frombuffer(out, np.uint8, whole).reshape(-1, item)[:] = shuffled.T
    return out


def _fits_header(image, dtype, width, height, channels, path) -> fits.Header:
    header = fits.Header()
    header["BITPIX"] = _FORMATS[image.get("sampleFormat")][1]
    header["NAXIS"] = 2 if channels == 1 else 3
    header["NAXIS1"], header["NAXIS2"] = width, height
    if channels > 1:
        header["NAXIS3"] = channels
    properties = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", fits.verify.VerifyWarning)  # a comment too long for its card is cut
        for child in image:
            if _name(child) == "Property":
                properties[child.get("id")] = child.get("value", child.text or "")
            elif _name(child) == "FITSKeyword":
                _add(header, child.get("name", ""), child.get("value", ""), child.get("comment", ""))
        if "IMAGETYP" not in header and image.get("imageType") in _IMAGE_TYPES:
            header["IMAGETYP"] = re.sub(r"(?<=.)(?=[A-Z])", " ", image.get("imageType"))
        if "EXPOSURE" not in header and "EXPTIME" in header:
            header["EXPOSURE"] = header["EXPTIME"]
        for identifier, keyword, kind in _PROPERTIES:
            if keyword not in header and identifier in properties:
                try:
                    header[keyword] = _printable(properties[identifier].strip()) if kind is str \
                        else kind(float(properties[identifier]))
                except (ValueError, OverflowError):
                    pass
    return header


def _printable(text: str) -> str:
    return re.sub(r"[^ -~]", "?", text)


def _add(header: fits.Header, name: str, value: str, comment: str) -> None:
    """One ``FITSKeyword`` as a card; one FITS cannot hold is left out."""
    name = name.strip().upper()
    if not _KEYWORD.fullmatch(name) or _STRUCTURAL.fullmatch(name):
        return
    comment, value = _printable(comment), value.strip()
    try:
        if name in ("HISTORY", "COMMENT"):
            header[name] = comment or _printable(value)
            return
        if len(value) >= 2 and value[0] == value[-1] == "'":
            parsed = _printable(value[1:-1].replace("''", "'").rstrip(" "))
        elif value in ("T", "F"):
            parsed = value == "T"
        elif re.fullmatch(r"[+-]?[0-9]{1,18}", value):
            parsed = int(value)
        else:
            try:
                parsed = float(value.replace("D", "E"))
                if not math.isfinite(parsed):
                    parsed = _printable(value)
            except ValueError:
                parsed = _printable(value) if value else None
        card = fits.Card(name if len(name) <= 8 else f"HIERARCH {name}", parsed, comment or None)
        str(card)  # astropy checks a card only when it is written out
        header.append(card)
    except (ValueError, fits.VerifyError):
        pass


def _keywords(header: fits.Header) -> str:
    out = []
    for card in header.cards:
        name, value, comment = card.keyword, card.value, card.comment
        if not name or not _KEYWORD.fullmatch(name) or _STRUCTURAL.fullmatch(name):
            continue
        if name in ("HISTORY", "COMMENT"):
            value, comment = "", str(value)
        elif isinstance(value, (bool, np.bool_)):
            value = "T" if value else "F"
        elif isinstance(value, (int, np.integer)):
            value = str(int(value))
        elif isinstance(value, (float, np.floating)):
            value = repr(float(value)).upper()
        elif isinstance(value, str):
            value = "'" + value.replace("'", "''") + "'"
        else:
            value = ""
        out.append(f"<FITSKeyword name={quoteattr(name)} value={quoteattr(value)} comment={quoteattr(comment)}/>")
    return "".join(out)


def _image_properties(header: fits.Header) -> str:
    out = []

    def add(identifier, kind, value):
        if kind == "String":
            out.append(f'<Property id="{identifier}" type="String">{escape(_printable(str(value)))}</Property>')
        else:
            out.append(f'<Property id="{identifier}" type="{kind}" value={quoteattr(str(value))}/>')

    # the total exposure of a stack is not the frames' own, so a master states only the latter
    one = header.get("NCOMBINE", 1) == 1
    for identifier, keyword, kind in (("Instrument:FrameExposureTime", "EXPOSURE", "Float32"),
                                      *((("Instrument:ExposureTime", "EXPOSURE", "Float32"),) if one else ()),
                                      ("Instrument:Filter:Name", "FILTER", "String"),
                                      ("Observation:Object:Name", "OBJECT", "String"),
                                      ("Instrument:Camera:XBinning", "XBINNING", "Int32"),
                                      ("Instrument:Camera:YBinning", "YBINNING", "Int32"),
                                      ("Instrument:Sensor:Temperature", "CCD-TEMP", "Float32")):
        if header.get(keyword) not in (None, ""):
            try:
                add(identifier, kind, header[keyword] if kind == "String"
                    else int(header[keyword]) if kind == "Int32" else float(header[keyword]))
            except (TypeError, ValueError):
                pass
    start = str(header.get("DATE-OBS", "")).strip()
    if re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d(\.\d+)?)?Z?", start):
        add("Observation:Time:Start", "TimePoint", start.removesuffix("Z") + "Z")
    return "".join(out)


def write(path, data: np.ndarray, header: fits.Header, *, creator: str = f"{COMMAND} {__version__}") -> None:
    """Write one monochrome image with its FITS header to a new file. Floating point pixels are stated to span 0 to 1
    and are written unscaled; where there is no data (NaN) they are written as 0, as other programs expect."""
    data = np.asarray(data)
    if data.ndim != 2 or not data.size:
        raise ValueError("an image of two dimensions is needed")
    if data.dtype.kind == "f":
        sample, bounds = "Float32", ' bounds="0:1"'
        data = np.where(np.isfinite(data), data, 0).astype("<f4", copy=False)
    elif data.dtype.kind == "u" and data.dtype.itemsize <= 2:
        sample, bounds = f"UInt{8 * data.dtype.itemsize}", ""
        data = data.astype(data.dtype.newbyteorder("<"))
    else:
        raise ValueError(f"cannot write {data.dtype} pixels")
    pixels = memoryview(np.ascontiguousarray(data)).cast("B")
    kind = str(header.get("IMAGETYP", "")).title().replace(" ", "").removesuffix("Frame")
    kind = f' imageType="{kind}"' if kind in _IMAGE_TYPES else ""
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    system = {"linux": "Linux", "darwin": "macOS", "win32": "Windows"}.get(sys.platform)

    def xml(position: int) -> bytes:
        image = (f'<Image id="integration" geometry="{data.shape[1]}:{data.shape[0]}:1" sampleFormat="{sample}"'
                 f'{bounds}{kind} colorSpace="Gray" location="attachment:{position}:{len(pixels)}" '
                 f'checksum="sha1:{hashlib.sha1(pixels).hexdigest()}">'
                 f"{_keywords(header)}{_image_properties(header)}</Image>")
        metadata = (f'<Property id="XISF:CreationTime" type="TimePoint" value="{created}"/>'
                    f'<Property id="XISF:CreatorApplication" type="String">{escape(_printable(creator))}</Property>'
                    f'<Property id="XISF:BlockAlignmentSize" type="UInt16" value="{_ALIGN}"/>'
                    + (f'<Property id="XISF:CreatorOS" type="String">{system}</Property>' if system else ""))
        return ('<?xml version="1.0" encoding="UTF-8"?>\n'
                f'<xisf version="1.0" xmlns="{_NAMESPACE}" '
                'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
                f'xsi:schemaLocation="{_NAMESPACE} http://pixinsight.com/xisf/xisf-1.0.xsd">'
                f"{image}<Metadata>{metadata}</Metadata></xisf>").encode()

    # The header states where the pixels start, which depends on its own length; the first guess leaves room.
    position = math.ceil((16 + len(xml(10 ** 15))) / _ALIGN) * _ALIGN
    head = xml(position)
    with open(Path(path), "xb") as file:
        file.write(_SIGNATURE + struct.pack("<I", len(head)) + bytes(4) + head)
        file.write(bytes(position - file.tell()))
        file.write(pixels)


def write_copy(path) -> Path:
    """An XISF copy of the FITS image at ``path``, beside it."""
    data, header = fits.getdata(path, header=True)
    if str(header.get("IMAGETYP", "")).strip().title() == "Master Flat":
        data = data / data.max()  # a flat's scale means nothing, and other software expects 0 to 1
    copy = Path(path).with_suffix(".xisf")
    write(copy, data, header)
    return copy
