import json
from pathlib import Path

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

RAW_DIR = Path("data/raw_pdf")
OUT_DIR = Path("data/processed_markdown")
IMAGE_DIR = OUT_DIR / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

def parse_pdfs():
    converter = DocumentConverter()
    chunker = HybridChunker(max_tokens=512, merge_peers=True)

    for pdf_path in RAW_DIR.glob("*.pdf"):
        print(f"Parsing {pdf_path.name}...")
        result = converter.convert(str(pdf_path))
        doc = result.document

        exported_images = []
        for image_idx, picture in enumerate(doc.pictures):
            pil_image = picture.get_image(doc)
            if pil_image is None:
                continue

            image_name = f"{pdf_path.stem}_image_{image_idx}.png"
            image_path = IMAGE_DIR / image_name
            pil_image.save(image_path)
            exported_images.append({
                "image_path": image_path.as_posix(),
                "caption": picture.caption_text(doc),
            })

        chunks_data = []
        for idx, chunk in enumerate(chunker.chunk(dl_doc=doc)):
            contextualized_text = chunker.contextualize(chunk=chunk)

            chunks_data.append({
                "chunk_id": f"{pdf_path.stem}_chunk_{idx}",
                "source_file": pdf_path.name,
                "text": contextualized_text,
                "images": exported_images,
            })

        out_file = OUT_DIR / f"{pdf_path.stem}.json"
        out_file.write_text(json.dumps(chunks_data, indent=2), encoding="utf-8")
        print(f"Saved {len(chunks_data)} chunks to {out_file}")

if __name__ == "__main__":
    parse_pdfs()
