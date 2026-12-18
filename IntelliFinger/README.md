# IntelliFinger — Fingerprint Recognition & Restoration Prototype

## Features
- Upload JPG/PNG/BMP grayscale or colour fingerprint images.
- Contrast normalisation, bilateral denoising and Gabor-bank enhancement.
- Adaptive binarisation and skeletonisation.
- Candidate ridge-ending and bifurcation extraction using crossing number.
- Local SQLite enrolment database.
- Experimental minutiae-based template matching.
- Quality estimate and candidate-match dashboard.

## Requirements
- Python 3.10–3.12 recommended
- Windows, macOS or Linux

## Run
1. Install Python.
2. Extract this project folder.
3. Open a terminal in the folder.
4. Create and activate a virtual environment (recommended):

   Windows:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

   macOS/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
6. Start the app:
   ```bash
   streamlit run app.py
   ```
7. Open the local URL shown in the terminal (usually http://localhost:8501).

## Demonstration procedure
1. Use a permitted fingerprint dataset or your own test images with consent.
2. Enrol multiple samples using unique subject codes.
3. Upload another sample from an enrolled finger in **Process & Match**.
4. Compare the candidate ranking and visualised minutiae.
5. Test an image from a different finger and compare the scores.
6. Record all genuine and impostor comparisons for evaluation.

## Important technical limitations
- This is an educational prototype, not a certified biometric product.
- Enhancement improves visible structures; it cannot recover genuinely missing ridge information.
- The quality score is a heuristic created for this prototype. It is not NFIQ 2.
- Minutiae extraction from noisy images can produce false or missed features.
- The matcher uses simple rotation/translation hypotheses and is not a validated production matcher.
- The displayed similarity score is not a calibrated probability of identity.
- The demo threshold must be calibrated on a development dataset, then evaluated on a separate held-out test set.
- Do not use the system for access control, policing, employment, financial decisions, or other high-impact identity decisions.
- Obtain permission and follow dataset licences and applicable privacy laws. The SQLite database stores fingerprint-derived templates locally; protect and delete it when no longer needed.

## Suggested next improvements
- Add NFIQ 2 quality assessment for supported 500 PPI plain-impression images.
- Replace the demo matcher with a validated minutiae matcher such as an appropriately licensed NBIS workflow.
- Add subject-disjoint train/validation/test splits and report FMR, FNMR, EER and TAR at a specified FMR.
- Add encrypted template storage, role-based access, audit logs and presentation-attack detection before any real deployment.
