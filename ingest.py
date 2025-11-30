import os
import sys
import fitz  # PyMuPDF

def ingest_pdf(pdf_path, output_folder="img-output"):
    """
    Converts a PDF file into a series of JPEG images, one per page.
    
    Args:
        pdf_path (str): Path to the source PDF file.
        output_folder (str): Directory to save the output JPEG images.
    """
    if not os.path.exists(pdf_path):
        print(f"Error: File '{pdf_path}' not found.")
        return

    # Create output directory if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created output folder: {output_folder}")

    try:
        doc = fitz.open(pdf_path)
        print(f"Processing '{pdf_path}' ({len(doc)} pages)...")

        for i, page in enumerate(doc):
            # Render page to an image (pixmap)
            # matrix=fitz.Matrix(2, 2) increases resolution (optional, but good for quality)
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2)) 
            
            output_filename = os.path.join(output_folder, f"page_{i + 1:03d}.jpg")
            
            # Save as JPEG
            pix.save(output_filename)
            print(f"Saved {output_filename}")
            
        print("Ingestion complete.")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <path_to_pdf>")
        # For testing purposes, if a file exists in testdocs, we could try to use it, 
        # but for now we'll just ask for input.
    else:
        ingest_pdf(sys.argv[1])
