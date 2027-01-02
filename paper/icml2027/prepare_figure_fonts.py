"""Re-embed this paper's figure fonts as searchable Type 1C subsets.

Run after regenerating plots. Regular LaTeX builds use the checked-in figures
directly. Tested with fontTools 4.47, pypdf 6.9 and Poppler on Windows.
"""
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import check_output
from tempfile import NamedTemporaryFile

from fontTools import agl
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from pypdf import PdfReader, PdfWriter
from pypdf._cmap import get_encoding
from pypdf.generic import (
    ArrayObject, ByteStringObject, DecodedStreamObject, DictionaryObject,
    NameObject as Name, NumberObject as Num, TextStringObject,
)


# Only the graphics included in the current manuscript.
HERE = Path(__file__).resolve().parent
FIGURES = (
    "figures/motivation-v6.pdf", "figures/frameworkV5.pdf",
    "figures/eval_judge_calls_decoupled.pdf", "figures/topk_tradeoff.pdf",
    "figures/privacy_utility_adduce.pdf", "figures/taper_effect_vertical_en.pdf",
    "supplement/vwy.pdf", "supplement/intervals-adduce.pdf",
    "supplement/intervals.pdf", "supplement/intervals-cot-n.pdf",
)


def stream(data):
    obj = DecodedStreamObject()
    obj.set_data(data)
    return obj.flate_encode()


def unicode_map(name, chars):
    pairs = [f"<{code:02X}> <{chr(u).encode('utf-16-be').hex().upper()}>" for code, u in sorted(chars.items())]
    lines = ["/CIDInit /ProcSet findresource begin", "12 dict begin", "begincmap",
             "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
             f"/CMapName /{name}-UCS def", "/CMapType 2 def",
             "1 begincodespacerange", "<00> <FF>", "endcodespacerange"]
    for pos in range(0, len(pairs), 100):
        batch = pairs[pos:pos + 100]
        lines.extend([f"{len(batch)} beginbfchar", *batch, "endbfchar"])
    lines.extend(["endcmap", "CMapName currentdict /CMap defineresource pop", "end end", ""])
    return stream("\n".join(lines).encode('ascii'))


def make_cff(name, ttf, glyphs):
    # Match the PDF's 1000-unit widths. Expand composites before reversing
    # TrueType winding and converting quadratic curves to cubic CFF curves.
    source = ttf.getGlyphSet()
    scale = 1000 / ttf["head"].unitsPerEm
    strings = {}
    for label, (gid, width) in glyphs.items():
        shape = DecomposingRecordingPen(source)
        source[ttf.getGlyphName(gid)].draw(shape)
        pen = T2CharStringPen(width, None, roundTolerance=0)
        shape.replay(TransformPen(ReverseContourPen(pen), (scale, 0, 0, scale, 0, 0)))
        strings[label] = pen.getCharString()
    builder = FontBuilder(1000, isTTF=False)
    builder.setupGlyphOrder(list(strings))
    builder.setupCFF(name, {}, strings, {})
    result = stream(builder.font.getTableData("CFF "))
    result[Name("/Subtype")] = Name("/Type1C")
    return result



def convert_simple_font(font):
    """Keep all original one-byte codes and geometry; embed the same outlines as CFF."""
    _, cmap = get_encoding(font)
    desc = font["/FontDescriptor"]
    data = desc["/FontFile2"].get_data()
    ttf = TTFont(BytesIO(data))
    digest = sha256(data + font['/ToUnicode'].get_data()).digest()
    tag = ''.join(chr(65 + n % 26) for n in digest[:6])
    name = tag + "+" + str(font['/BaseFont']).split("+")[-1].lstrip("/")
    glyphs = {'.notdef': (0, 0)}
    diffs = ArrayObject()
    if font.get("/Encoding") == "/WinAnsiEncoding":
        encoding = ttf.getBestCmap()
        lookup = lambda code, u: encoding[u]
    elif "/Encoding" not in font:
        # ReportLab subsets use their own one-byte mapping in cmap (1,0).
        encoding = ttf["cmap"].getcmap(1, 0).cmap
        lookup = lambda code, u: encoding[code]
    else:
        raise ValueError(f"Unexpected encoding {font.get('/Encoding')}")
    for char in sorted(k for k in cmap if isinstance(k, str)):
        code, u = ord(char), ord(cmap[char])
        if not u or (u == code == 127 and code not in encoding):
            continue
        gid = ttf.getGlyphID(lookup(code, u))
        width = font["/Widths"][code-font["/FirstChar"]]
        label = agl.UV2AGL.get(u, f'uni{u:04X}' if u < 65536 else f'u{u:X}')
        if label in glyphs or not gid:
            raise ValueError(f"Unexpected glyph {label}")
        glyphs[label] = (gid, width)
        diffs.extend([Num(code), Name('/' + label)])
    del desc['/FontFile2']
    desc[Name('/FontName')] = Name('/' + name)
    desc[Name('/FontFile3')] = make_cff(name, ttf, glyphs)
    desc[Name('/Flags')] = Num((desc['/Flags'] & ~4) | 32)
    font[Name('/Subtype')] = Name('/Type1')
    font[Name('/BaseFont')] = desc['/FontName']
    font[Name('/Encoding')] = DictionaryObject({Name('/Type'): Name('/Encoding'), Name('/Differences'): diffs})
    return None


def convert_font(font):
    if font["/Subtype"] == "/TrueType":
        return convert_simple_font(font)
    encoding, cmap = get_encoding(font)
    if encoding != 'utf-16-be' or font.get('/Encoding') != '/Identity-H':
        raise ValueError('Expected an Identity-H font, got ' + str(font.get('/Encoding')))
    child = font["/DescendantFonts"][0].get_object()
    if child["/Subtype"] != "/CIDFontType2":
        raise ValueError('Expected an Identity-H CIDFontType2 subset')
    desc = child["/FontDescriptor"]
    data = desc["/FontFile2"].get_data()
    ttf = TTFont(BytesIO(data))
    gids = child["/CIDToGIDMap"]
    table = None if gids == '/Identity' else gids.get_data()

    # CID widths have two possible representations, both in 1/1000 em units.
    widths = {}
    items = iter(child["/W"])
    for start in items:
        run = next(items)
        if isinstance(run, ArrayObject):
            widths.update(enumerate(run, start))
        else:
            widths.update(dict.fromkeys(range(start, run + 1), next(items)))

    # Assign unique subset tags even for different plots using the same source font.
    digest = sha256(data + font['/ToUnicode'].get_data()).digest()
    tag = ''.join(chr(65 + n % 26) for n in digest[:6])
    name = tag + "+" + str(font['/BaseFont']).split("+")[-1].lstrip("/")
    chars, recode, advances = {}, {}, {}
    glyphs = {'.notdef': (0, 0)}
    diffs = ArrayObject()
    other = iter(range(128, 256))
    for char in sorted(k for k in cmap if isinstance(k, str)):
        cid, u = ord(char), ord(cmap[char])
        code = u if 32 <= u <= 126 else next(other, None)
        if code is None:
            raise ValueError(f"Too many characters for a simple font: {name}")
        label = agl.UV2AGL.get(u, f'uni{u:04X}' if u < 65536 else f'u{u:X}')
        gid = cid if table is None else int.from_bytes(table[2*cid:2*cid+2], 'big')
        if not gid or gid >= len(ttf.getGlyphOrder()) or label in glyphs:
            raise ValueError(f'Unsupported mapping in {name}: CID {cid}, U+{u:04X}')
        advances[code] = widths.get(cid, child.get("/DW", Num(1000)))
        glyphs[label] = (gid, advances[code])
        chars[code], recode[cid] = u, code
        diffs.extend([Num(code), Name('/' + label)])

    del desc['/FontFile2']
    desc[Name('/FontName')] = Name('/' + name)
    desc[Name('/FontFile3')] = make_cff(name, ttf, glyphs)
    first, last = min(chars), max(chars)
    font.clear()
    font.update({
        Name('/Type'): Name('/Font'), Name('/Subtype'): Name('/Type1'),
        Name('/BaseFont'): desc['/FontName'], Name('/FontDescriptor'): desc.indirect_reference,
        Name('/FirstChar'): Num(first), Name('/LastChar'): Num(last),
        Name('/Widths'): ArrayObject(advances.get(c, Num(0)) for c in range(first, last + 1)),
        Name('/Encoding'): DictionaryObject({Name('/Type'): Name('/Encoding'), Name('/Differences'): diffs}),
        Name('/ToUnicode'): unicode_map(name, chars),
    })
    return recode


def convert(data):
    reader = PdfReader(BytesIO(data))
    page, = reader.pages
    fonts = page["/Resources"]["/Font"]
    if all(f.get_object()['/Subtype'] == '/Type1' for f in fonts.values()):
        return data
    codes = {key: convert_font(ref.get_object()) for key, ref in fonts.items()}
    # Update text strings only. Keep TJ offsets, text matrices and drawing ops.
    contents = page.get_contents()
    ops = contents.operations
    active = {}
    for args, op in ops:
        if op == b'Tf':
            active = codes[args[0]]
        elif active and op in (b'Tj', b'TJ'):
            strings = args[0] if op == b'TJ' else args
            for i, item in enumerate(strings):
                if isinstance(item, (ByteStringObject, TextStringObject)):
                    cids = item.original_bytes.decode('utf-16-be')
                    strings[i] = ByteStringObject(bytes(active[ord(c)] for c in cids))
        elif op in (b"'", b'"'):
            raise ValueError('Unexpected text operator')
    contents.operations = ops
    # The writer clones the page tree, not pypdf's flattened view of the page.
    if any(codes.values()):
        page.indirect_reference.get_object()[Name('/Contents')] = stream(contents.get_data())
    out = BytesIO()
    PdfWriter(clone_from=reader).write(out)
    return out.getvalue()


def prepare(path):
    original = path.read_bytes()
    result = convert(original)
    # Check all font resources, including those in nested forms. A new export
    # with a different encoding or changed labels must never replace the input.
    rows = check_output(["pdffonts", "-"], input=result).splitlines()[2:]
    if not rows or any(not re.search(rb"\sType 1C?\s+\S+\s+yes\s+", row) for row in rows):
        raise ValueError(f"Unexpected font in {path.name}")
    if result == original:
        return False

    def labels(data):
        return check_output(["pdftotext", "-raw", "-enc", "UTF-8", "-", "-"], input=data)

    if labels(original) != labels(result):
        raise ValueError(f"Figure labels changed in {path.name}")

    backup = path.parent.parent / ".build" / "before-type1" / path.parent.name
    backup.mkdir(parents=True, exist_ok=True)
    version = sha256(original).hexdigest()[:12]
    saved = backup / f"{path.stem}-{version}.pdf"
    if not saved.exists():
        saved.write_bytes(original)
    if saved.read_bytes() != original or path.read_bytes() != original:
        raise ValueError(f"Input changed during conversion: {path.name}")
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(result)
    Path(temp.name).replace(path)
    return True


if __name__ == "__main__":
    for relative in FIGURES:
        action = "Converted" if prepare(HERE / relative) else "Verified"
        print(action, relative)
