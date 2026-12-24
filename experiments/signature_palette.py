"""Retint the original vector ECDF. Preserve the line paths, dash patterns and legend."""
from pathlib import Path
import pymupdf

root = Path(__file__).resolve().parent
source = root / "signature_ecdf_original.pdf"
destination = root.parent / "figures" / "signature_ecdf.pdf"
strokes = {
    b"0.1098039216 0.4235294118 0.4549019608 RG": b"0.518 0.247 0.251 RG",
    b"0.6470588235 0.3529411765 0.1960784314 RG": b"0.16 0.16 0.15 RG",
    b"0.2078431373 0.3568627451 0.5882352941 RG": b"0.32 0.31 0.30 RG",
}
with pymupdf.open(source) as doc:
    stream_id, = doc[0].get_contents()
    stream = doc.xref_stream(stream_id)
    for old, new in strokes.items():
        assert old in stream
        stream = stream.replace(old, new)
    doc.update_stream(stream_id, stream)
    doc.save(destination, deflate=True)
with pymupdf.open(source) as original, pymupdf.open(destination) as updated:
    assert original[0].get_text() == updated[0].get_text()
    assert [p["items"] for p in original[0].get_drawings()] == [p["items"] for p in updated[0].get_drawings()]
