# Local document-processing smoke test

This manual integration check exercises the real Docker OCR service with a
synthetic image. It does not read or modify `data/raw/` and does not create
ground-truth, review, or evaluation records. The extraction output is written
under a temporary directory and removed when the Python block exits.

1. From the project root, start the OCR service:

   ```powershell
   docker compose up --build -d ocr
   ```

2. Confirm the local endpoint is healthy:

   ```powershell
   curl.exe --fail --silent --show-error http://127.0.0.1:8001/health
   ```

   The response should report `"status": "ok"` and English OCR availability.

3. Open the project virtual environment's Python interpreter:

   ```powershell
   .\.venv\Scripts\python.exe
   ```

   Paste this block into the Python prompt:

   ```python
   from pathlib import Path
   from tempfile import TemporaryDirectory

   import cv2
   import numpy as np

   from app.pipeline.service import DocumentProcessingService
   from app.pipeline.storage import ExtractionStore

   image = np.full((900, 1600, 3), 255, dtype=np.uint8)
   cv2.putText(
       image,
       "INSPECTION ID: UT-TEST-001",
       (40, 120),
       cv2.FONT_HERSHEY_SIMPLEX,
       2,
       (0, 0, 0),
       4,
   )
   success, encoded = cv2.imencode(".png", image)
   assert success

   with TemporaryDirectory() as temporary_directory:
       store = ExtractionStore(Path(temporary_directory) / "extracted")
       record = DocumentProcessingService(store=store).process_bytes(
           "synthetic-ut.png",
           encoded.tobytes(),
       )
       output = (
           store.storage_directory
           / record.document_id
           / f"{record.extraction_record_id}.json"
       )
       assert output.is_file()
       print("Pipeline smoke test passed:", record.document_id, record.extraction_record_id)
   ```

4. Exit the interpreter. If you started the OCR service solely for this smoke
   test, stop it when finished:

   ```powershell
   docker compose down
   ```

   If the service was already running or is shared with another task, leave it
   running.

The pipeline intentionally rejects a non-loopback `NDTIQ_OCR_SERVICE_URL`.
The generated record is temporary; the test prints identifiers only and does
not print OCR text or candidate values.
