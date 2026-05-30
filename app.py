
import os
import io
import json
import re
import base64
from flask import Flask, render_template, request, jsonify, send_file
from groq import Groq
from dotenv import load_dotenv
import pdfplumber
import fitz  # PyMuPDF — renders scanned PDF pages to images for OCR
from PIL import Image
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from datetime import datetime
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
load_dotenv()

# ─── CONFIG ───────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TEXT_MODEL   = "llama-3.3-70b-versatile"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
# ──────────────────────────────────────────────────────────

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

client = Groq(api_key=GROQ_API_KEY)

OCR_PROMPT = (
    "Extract ALL text from this invoice image verbatim. Include every number, name, "
    "date, address, and the complete line-item table with its columns (Line, Part No, "
    "Description, HSN/SAC Code, Qty, UOM, Unit Price, Taxable Value, Tax Type, Tax Rate, "
    "Tax Amount) as well as all totals. Output plain text only, with no commentary."
)

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}

# In-memory session store: session_id -> {invoices: [], chat_history: []}
sessions = {}

def allowed_file(f):
    return "." in f and f.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# ── OCR A SINGLE IMAGE VIA VISION MODEL ───────────────────
def ocr_image_b64(b64, media_type):
    response = client.chat.completions.create(
        model=VISION_MODEL,
        max_tokens=2048,
        temperature=0,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}},
                {"type": "text", "text": OCR_PROMPT}
            ]
        }]
    )
    return (response.choices[0].message.content or "").strip()

# ── EXTRACT TEXT FROM PDF ─────────────────────────────────
def extract_text_from_pdf(filepath):
    # First try the PDF text layer (fast, exact for digital invoices).
    pages = []
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            t = page.extract_text() or ""
            for table in page.extract_tables():
                for row in table:
                    if row:
                        t += "\n" + " | ".join([str(c or "") for c in row])
            pages.append(t.strip())

    # Scanned invoices have no text layer, so pdfplumber returns (near) nothing.
    # Render those pages to images and OCR them with the vision model.
    if any(len(t) < 30 for t in pages):
        doc = fitz.open(filepath)
        for i, t in enumerate(pages):
            if len(t) < 30:
                pix = doc[i].get_pixmap(dpi=200)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                pages[i] = ocr_image_b64(b64, "image/jpeg")
        doc.close()

    return "\n\n".join(p for p in pages if p).strip()

# ── EXTRACT TEXT FROM IMAGE ───────────────────────────────
def extract_text_from_image(filepath):
    with open(filepath, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    ext = filepath.rsplit(".", 1)[1].lower()
    media_type = f"image/{'jpeg' if ext in ['jpg','jpeg'] else 'png'}"
    return ocr_image_b64(b64, media_type)

# ── BUILD SYSTEM PROMPT WITH ALL INVOICES ─────────────────
def build_system_prompt(invoices):
    invoice_context = ""
    for i, inv in enumerate(invoices, 1):
        invoice_context += f"\n\n--- INVOICE {i}: {inv['filename']} ---\n{inv['text']}\n"

    return f"""You are an intelligent invoice processing assistant. The user has uploaded {len(invoices)} invoice(s).

CRITICAL: Use ONLY the actual invoice content provided below. Never invent, simulate, assume, or use placeholder/example data. If a requested field is not present in the content, write "N/A" for it — do not guess.

You have full access to all invoice content below. You can:
- Extract structured data (vendor, customer, items, amounts, GST, dates, etc.)
- Compare invoices
- Summarize invoices
- Find specific information across all invoices
- Calculate totals, averages, differences
- Answer any question about the invoices
- When user asks to export data, respond with a JSON block wrapped in ```export ... ``` tags containing an array of invoice objects

When extracting or summarizing, be detailed and structured.
When exporting, always use this format:
```export
[{{"invoice": "filename", "vendor_or_customer": "...", "invoice_no": "...", "date": "...", "total_amount": "...", "items": []}}]
```

UPLOADED INVOICES:
{invoice_context}
"""

# ── CHAT WITH AGENT ───────────────────────────────────────
def chat_with_agent(session_id, user_message):
    session = sessions.get(session_id)
    if not session:
        return "Session not found. Please refresh.", None

    invoices = session["invoices"]
    if not invoices:
        return "No invoices uploaded yet. Please upload at least one invoice first.", None

    history = session["chat_history"]

    messages = [{"role": "system", "content": build_system_prompt(invoices)}]
    messages += history
    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=TEXT_MODEL,
        max_tokens=3000,
        messages=messages
    )

    reply = response.choices[0].message.content or ""

    # Save to history
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": reply})
    session["chat_history"] = history[-20:]  # keep last 20 messages

    # Check for export block
    export_data = None
    export_match = re.search(r'```export\s*(.*?)```', reply, re.DOTALL)
    if export_match:
        try:
            export_data = json.loads(export_match.group(1).strip())
        except:
            pass

    return reply, export_data

# ── EXPORT TO EXCEL ───────────────────────────────────────
def export_to_excel(data):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Invoices"

    header_fill = PatternFill("solid", fgColor="1a1a2e")
    header_font = Font(bold=True, color="FFFFFF", size=11)

    if isinstance(data, list) and len(data) > 0:
        # Get all unique keys across all invoice objects (excluding 'items')
        all_keys = []
        for inv in data:
            for k in inv.keys():
                if k != "items" and k not in all_keys:
                    all_keys.append(k)

        # Write headers
        for col, key in enumerate(all_keys, 1):
            cell = ws.cell(row=1, column=col, value=key.replace("_", " ").title())
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")

        # Write data rows
        for row, inv in enumerate(data, 2):
            for col, key in enumerate(all_keys, 1):
                ws.cell(row=row, column=col, value=str(inv.get(key, "")))
            if row % 2 == 0:
                for col in range(1, len(all_keys) + 1):
                    ws.cell(row=row, column=col).fill = PatternFill("solid", fgColor="f0f4ff")

        # Auto width
        for col in range(1, len(all_keys) + 1):
            ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = 22

    filename = f"invoices_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    filepath = os.path.join("outputs", filename)
    os.makedirs("outputs", exist_ok=True)
    wb.save(filepath)
    return filepath

# ── FLASK ROUTES ──────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/session/new", methods=["POST"])
def new_session():
    session_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
    sessions[session_id] = {"invoices": [], "chat_history": []}
    return jsonify({"session_id": session_id})

@app.route("/upload/<session_id>", methods=["POST"])
def upload(session_id):
    if session_id not in sessions:
        return jsonify({"error": "Invalid session"}), 400

    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400

    file = request.files["file"]
    if not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    filename  = secure_filename(file.filename)
    unique    = f"{datetime.now().strftime('%H%M%S%f')}_{filename}"
    filepath  = os.path.join(app.config["UPLOAD_FOLDER"], unique)
    os.makedirs("uploads", exist_ok=True)
    file.save(filepath)

    ext = filename.rsplit(".", 1)[1].lower()
    try:
        text = extract_text_from_pdf(filepath) if ext == "pdf" else extract_text_from_image(filepath)
    except Exception as e:
        return jsonify({"error": f"Extraction failed: {str(e)}"}), 500

    sessions[session_id]["invoices"].append({
        "filename": filename,
        "filepath": filepath,
        "text": text
    })

    return jsonify({
        "success": True,
        "filename": filename,
        "invoice_count": len(sessions[session_id]["invoices"]),
        "preview": text[:200] + "..." if len(text) > 200 else text
    })

@app.route("/chat/<session_id>", methods=["POST"])
def chat(session_id):
    data    = request.json
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"error": "Empty message"}), 400

    reply, export_data = chat_with_agent(session_id, message)

    return jsonify({
        "reply": reply,
        "has_export": export_data is not None,
        "export_data": export_data
    })

@app.route("/export/<session_id>", methods=["POST"])
def export(session_id):
    data     = request.json.get("data", [])
    filepath = export_to_excel(data)
    return send_file(filepath, as_attachment=True)

@app.route("/clear/<session_id>", methods=["POST"])
def clear(session_id):
    if session_id in sessions:
        sessions[session_id] = {"invoices": [], "chat_history": []}
    return jsonify({"success": True})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
