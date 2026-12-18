import os, re, json, time, random, getpass
from groq import Groq
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
import gradio as gr

# ───────────────────────── API KEY ─────────────────────────
# Best: Colab sidebar → 🔑 Secrets → add GROQ_API_KEY → enable notebook access.
# Otherwise you'll be asked to paste it.
try:
    from google.colab import userdata
    GROQ_API_KEY = userdata.get("GROQ_API_KEY")
except Exception:
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or getpass.getpass("Groq API key: ")

client = Groq(api_key=GROQ_API_KEY)
def available_models():
    """Ask Groq which chat models your key can use, so nothing breaks when models are retired."""
    try:
        ids = [m.id for m in client.models.list().data]
    except Exception:
        ids = []
    skip = ("whisper", "tts", "guard", "orpheus", "playai", "embed", "safeguard")
    ids = [i for i in ids if not any(s in i.lower() for s in skip)]
    pref = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "llama-3.1-8b-instant", "openai/gpt-oss-20b"]
    ordered = [p for p in pref if p in ids] + [i for i in ids if i not in pref]
    return ordered or pref

MODELS = available_models()
print("Models available:", MODELS)
NOT_FOUND = "I couldn't find this in the document."
MAX_Q = 15

# ───────────────────────── LLM helper ─────────────────────────
def llm(messages, model, temperature=0.0, json_mode=False, max_tokens=1600):
    for attempt in range(4):
        try:
            kw = dict(model=model, messages=messages,
                      temperature=temperature, max_tokens=max_tokens)
            if json_mode:
                kw["response_format"] = {"type": "json_object"}
            return client.chat.completions.create(**kw).choices[0].message.content
        except Exception as e:
            transient = any(k in str(e).lower() for k in ("rate", "429", "overloaded", "timeout", "503"))
            if attempt == 3 or not transient:
                raise
            time.sleep(10 * (attempt + 1))

# ───────────────────────── Document store ─────────────────────────
STOP = set("""a an and are as at be but by do does for from has have how i if in into is it its of on or
our so than that the their them then there these they this to was we were what when where which who whom
why will with would you your can could should about tell me please explain give""".split())

def tok(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 1]

class Doc:
    name = None
    pages = []     # [(page_no, text)]
    chunks = []    # [{"page":int, "text":str}]
    bm25 = None

DOC = Doc()

def chunk_text(text, size=1000, overlap=150):
    out, i = [], 0
    while i < len(text):
        j = min(len(text), i + size)
        if j < len(text):                       # try to end on a sentence boundary
            k = text.rfind(". ", i + size // 2, j)
            j = k + 1 if k != -1 else j
        out.append(text[i:j].strip())
        if j >= len(text):
            break
        i = max(j - overlap, i + 1)
    return [c for c in out if len(c) > 40]

def load_pdf(path):
    if not path:
        return "No file selected."
    try:
        reader = PdfReader(path)
        pages = []
        for n, p in enumerate(reader.pages, 1):
            t = re.sub(r"\s+", " ", p.extract_text() or "").strip()
            if t:
                pages.append((n, t))
    except Exception as e:
        return f"Could not read this PDF: {e}"
    if not pages:
        return "This PDF has no extractable text (it may be a scanned image). OCR it first, then upload."
    chunks = [{"page": n, "text": c} for n, t in pages for c in chunk_text(t)]
    DOC.name, DOC.pages, DOC.chunks = os.path.basename(path), pages, chunks
    DOC.bm25 = BM25Okapi([tok(c["text"]) or ["_"] for c in chunks])
    words = sum(len(t.split()) for _, t in pages)
    return f"**{DOC.name}**  \n{len(reader.pages)} pages · {words:,} words · {len(chunks)} passages indexed"

def retrieve(query, k=6):
    q = tok(query)
    if not q:
        return []
    scores = DOC.bm25.get_scores(q)
    top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    top = [i for i in top if scores[i] > 0]
    return [DOC.chunks[i] for i in sorted(top)]

def spread(items, n):
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]

def fmt_ctx(chunks):
    return "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in chunks)

# ───────────────────────── Q&A (grounded) ─────────────────────────
QA_SYSTEM = f"""You answer questions about a single PDF using ONLY the excerpts provided.
Rules:
1. Use nothing but the excerpts. No outside knowledge, no guessing, no filling gaps.
2. If the excerpts do not contain the answer, reply exactly: {NOT_FOUND}
3. If they only partly answer, give what is supported and state plainly what is missing.
4. Cite the page after each claim, like (p. 4). Only cite pages that appear in the excerpts.
5. Be concise and precise. Preserve numbers, names and terms exactly as written."""

SUMMARY_RE = re.compile(r"\b(summar|overview|gist|tl;?dr|about (this|the) (pdf|document|paper|file|book)|"
                        r"main (idea|point|topic|theme)s?|what is this (pdf|document|paper|file))", re.I)

def answer(q, prev, model):
    if not DOC.chunks:
        return "Upload a PDF first."
    if SUMMARY_RE.search(q):
        ctx = spread(DOC.chunks, 8)
    else:
        last_user = next((m["content"] for m in reversed(prev) if m["role"] == "user"), "")
        query = q if (len(q.split()) >= 6 or not last_user) else f"{last_user} {q}"
        ctx = retrieve(query)
        if not ctx:
            return NOT_FOUND
    msgs = [{"role": "system", "content": QA_SYSTEM}]
    for m in prev[-6:]:
        msgs.append({"role": m["role"], "content": str(m["content"])})
    msgs.append({"role": "user", "content": f"EXCERPTS:\n{fmt_ctx(ctx)}\n\nQUESTION: {q}"})
    return llm(msgs, model, max_tokens=900).strip()

def ask(message, history, model):
    history = history or []
    message = (message or "").strip()
    if not message:
        return "", history
    try:
        reply = answer(message, history, model)
    except Exception as e:
        reply = f"Something went wrong talking to Groq: {e}"
    return "", history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]

# ───────────────────────── Summary ─────────────────────────
def blocks(max_chars=6500, cap=40):
    text, out, cur = "", [], ""
    for n, t in DOC.pages:
        piece = f"[Page {n}] {t}\n"
        if len(cur) + len(piece) > max_chars and cur:
            out.append(cur); cur = ""
        while len(piece) > max_chars:
            out.append(piece[:max_chars]); piece = piece[max_chars:]
        cur += piece
    if cur:
        out.append(cur)
    return spread(out, cap), len(out) > cap

SUM_MAP = ("Summarise the passage below as 5-8 tight bullet points. Use ONLY what the text says. "
           "Keep key facts, figures and definitions, and note page numbers like (p. 3).")

def summarize(style, model, progress=gr.Progress()):
    if not DOC.chunks:
        return "Upload a PDF first."
    try:
        bl, trimmed = blocks()
        if len(bl) == 1:
            notes = bl[0]
        else:
            parts = []
            for i, b in enumerate(bl):
                progress((i + 1) / (len(bl) + 1), desc=f"Reading part {i + 1} of {len(bl)}")
                parts.append(llm([{"role": "system", "content": SUM_MAP},
                                  {"role": "user", "content": b}], model, max_tokens=500))
            notes = "\n\n".join(parts)
            while len(notes) > 14000:            # condense further for very long documents
                groups = [notes[i:i + 9000] for i in range(0, len(notes), 9000)]
                notes = "\n\n".join(llm([{"role": "system", "content": SUM_MAP},
                                         {"role": "user", "content": g}], model, max_tokens=500) for g in groups)
        progress(0.95, desc="Writing summary")
        if style == "Brief":
            spec = "Write one paragraph (max 120 words), then 5 key takeaways as bullets."
        else:
            spec = ("Write a structured summary: a short overview paragraph, then sections with plain headings "
                    "covering the document's main parts, then a list of key conclusions.")
        final = llm([{"role": "system", "content":
                      "You write faithful summaries from notes of a PDF. Use ONLY the notes. Do not add outside "
                      "information. Keep page references like (p. 3) where useful. " + spec},
                     {"role": "user", "content": notes}], model, max_tokens=1400)
        note = "\n\n*Long document: parts were sampled evenly across the pages.*" if trimmed else ""
        return final.strip() + note
    except Exception as e:
        return f"Something went wrong: {e}"

# ───────────────────────── Quiz ─────────────────────────
QUIZ_SYSTEM = """You write multiple-choice quizzes from document excerpts.
Rules:
- Every question must be answerable from the excerpts alone. No outside knowledge.
- Exactly 4 options per question, one correct, three plausible but clearly wrong according to the excerpts.
- Do not write questions about the PDF's formatting, and avoid "all/none of the above".
- Spread questions across different excerpts and pages.
Return ONLY JSON: {"questions":[{"question":str,"options":[str,str,str,str],"answer_index":0-3,
"explanation":"one sentence citing the excerpt","page":int}]}"""

def gen_quiz(n, difficulty, model):
    blank = [None, "Upload a PDF first.", gr.update(visible=False), "", ""] + \
            [gr.update(visible=False, value=None) for _ in range(MAX_Q)]
    if not DOC.chunks:
        return blank
    n = int(n)
    try:
        ctx = spread(DOC.chunks, min(len(DOC.chunks), max(6, n * 2)))
        ctx_txt = fmt_ctx(ctx)[:11000]
        raw = llm([{"role": "system", "content": QUIZ_SYSTEM},
                   {"role": "user", "content": f"Write {n} {difficulty.lower()} questions.\n\nEXCERPTS:\n{ctx_txt}"}],
                  model, temperature=0.4, json_mode=True, max_tokens=3500)
        data = json.loads(raw).get("questions", [])
    except Exception as e:
        blank[1] = f"Could not generate the quiz: {e}"
        return blank
    quiz = []
    for q in data:
        try:
            opts = [str(o).strip() for o in q["options"]]
            correct = opts[int(q["answer_index"])]
            if len(opts) != 4 or len(set(opts)) != 4:
                continue
            random.shuffle(opts)
            quiz.append({"q": str(q["question"]).strip(), "options": opts, "correct": correct,
                         "why": str(q.get("explanation", "")).strip(), "page": q.get("page")})
        except Exception:
            continue
    quiz = quiz[:n]
    if not quiz:
        blank[1] = "The model returned no usable questions. Try again, or pick the 70B model."
        return blank
    radios = []
    for i in range(MAX_Q):
        if i < len(quiz):
            radios.append(gr.update(visible=True, label=f"{i + 1}.  {quiz[i]['q']}",
                                    choices=quiz[i]["options"], value=None))
        else:
            radios.append(gr.update(visible=False, value=None))
    return [quiz, f"{len(quiz)} questions ready. Choose your answers, then submit.",
            gr.update(visible=True), "", ""] + radios

ATTEMPTS = []

def grade(quiz, *answers):
    if not quiz:
        return "", "Generate a quiz first.", ""
    score, lines = 0, []
    for i, q in enumerate(quiz):
        a = answers[i]
        ok = a == q["correct"]
        score += ok
        verdict = "Correct" if ok else ("Skipped" if a is None else "Incorrect")
        pg = f" · p. {q['page']}" if q.get("page") else ""
        line = f"**{i + 1}. {verdict}**{pg}  \n{q['q']}  \n"
        if not ok:
            line += f"Your answer: {a or '—'}  \n"
        line += f"Answer: {q['correct']}  \n*{q['why']}*"
        lines.append(line)
    total = len(quiz)
    pct = round(100 * score / total)
    ATTEMPTS.append((len(ATTEMPTS) + 1, score, total, pct))
    card = (f'<div class="scorecard"><div class="big">{score}<span>/ {total}</span></div>'
            f'<div class="pct">{pct}%</div></div>')
    hist = "| Attempt | Score | % |\n|---|---|---|\n" + \
           "\n".join(f"| {a} | {s} / {t} | {p}% |" for a, s, t, p in ATTEMPTS)
    best = max(p for *_, p in ATTEMPTS)
    return card, "\n\n---\n\n".join(lines), f"#### Attempts · best {best}%\n\n{hist}"

# ───────────────────────── UI ─────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Instrument+Serif:ital@0;1&display=swap');
.gradio-container{max-width:1080px!important;margin:0 auto!important;background:#fff!important;font-family:'Inter',sans-serif!important}
footer{display:none!important}
*{box-shadow:none!important}
#hero{padding:44px 0 28px;border-bottom:1px solid #000;margin-bottom:28px}
#hero h1{font-family:'Instrument Serif',serif;font-weight:400;font-size:64px;line-height:1;letter-spacing:-0.02em;margin:0;color:#000}
#hero h1 em{font-style:italic}
#hero p{margin:14px 0 0;font-size:13px;letter-spacing:.14em;text-transform:uppercase;color:#555}
.sidebar-label,.gradio-container label span,.gradio-container .block-label{font-size:11px!important;letter-spacing:.12em;text-transform:uppercase;font-weight:500!important;color:#000!important}
.tab-nav button,.tabs button[role=tab]{font-size:12px!important;letter-spacing:.14em;text-transform:uppercase;border-radius:0!important;color:#777!important;border:none!important;border-bottom:1px solid transparent!important}
.tab-nav button.selected,.tabs button[role=tab].selected{color:#000!important;border-bottom:2px solid #000!important;background:transparent!important}
.tabs{border:none!important}
button{border-radius:0!important;letter-spacing:.06em}
button.primary{background:#000!important;color:#fff!important;border:1px solid #000!important}
button.primary:hover{background:#fff!important;color:#000!important}
button.secondary{background:#fff!important;color:#000!important;border:1px solid #000!important}
button.secondary:hover{background:#000!important;color:#fff!important}
textarea,input,select,.wrap,.block{border-radius:0!important}
.block{border-color:#d4d4d4!important}
.message.user,.user.message,[data-testid=user]{background:#000!important;color:#fff!important;border:1px solid #000!important;border-radius:0!important}
.message.bot,.bot.message,[data-testid=bot]{background:#fff!important;color:#000!important;border:1px solid #000!important;border-radius:0!important}
.message.user *,[data-testid=user] *{color:#fff!important}
.scorecard{border:1px solid #000;padding:28px 32px;display:flex;align-items:baseline;justify-content:space-between;margin:8px 0 18px}
.scorecard .big{font-family:'Instrument Serif',serif;font-size:84px;line-height:1;color:#000}
.scorecard .big span{font-size:28px;color:#666;margin-left:10px}
.scorecard .pct{font-family:'Instrument Serif',serif;font-style:italic;font-size:40px;color:#000}
.prose h4,.prose h3{font-family:'Instrument Serif',serif;font-weight:400}
table{border-collapse:collapse!important}
th,td{border:1px solid #000!important;padding:6px 12px!important;color:#000!important}
"""

theme = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral, secondary_hue=gr.themes.colors.neutral,
    neutral_hue=gr.themes.colors.neutral,
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
).set(
    body_background_fill="#fff", body_text_color="#000",
    block_background_fill="#fff", block_border_color="#d4d4d4", block_radius="0px",
    input_background_fill="#fff", input_radius="0px", input_border_color="#000",
    button_primary_background_fill="#000", button_primary_text_color="#fff",
    button_primary_background_fill_hover="#fff", button_primary_text_color_hover="#000",
    button_large_radius="0px", button_small_radius="0px",
    checkbox_background_color_selected="#000", checkbox_border_color_selected="#000",
    slider_color="#000",
)

FORCE_LIGHT = "() => { document.body.classList.remove('dark'); }"

with gr.Blocks(theme=theme, css=CSS, js=FORCE_LIGHT, title="Folio") as demo:
    gr.HTML('<div id="hero"><h1>Folio<em>.</em></h1>'
            '<p>Read a document &nbsp;/&nbsp; Question it &nbsp;/&nbsp; Be tested on it</p></div>')

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=260):
            pdf = gr.File(label="Document", file_types=[".pdf"], type="filepath")
            status = gr.Markdown("No document loaded.")
            model = gr.Dropdown(MODELS, value=MODELS[0], label="Model")
            gr.Markdown("<small style='color:#666'>Answers come only from the PDF. "
                        "If it isn't in there, Folio says so.</small>")

        with gr.Column(scale=3):
            with gr.Tabs():
                with gr.Tab("Ask"):
                    chat = gr.Chatbot(type="messages", height=440, show_label=False)
                    with gr.Row():
                        box = gr.Textbox(placeholder="Ask something about the document…", show_label=False,
                                         scale=6, container=False)
                        send = gr.Button("Send", variant="primary", scale=1)
                    clear = gr.Button("Clear conversation", variant="secondary", size="sm")

                with gr.Tab("Summary"):
                    style = gr.Radio(["Brief", "Detailed"], value="Brief", label="Length")
                    sum_btn = gr.Button("Summarise", variant="primary")
                    sum_out = gr.Markdown()

                with gr.Tab("Quiz"):
                    with gr.Row():
                        n_q = gr.Slider(3, MAX_Q, value=8, step=1, label="Questions")
                        diff = gr.Radio(["Easy", "Medium", "Hard"], value="Medium", label="Difficulty")
                    gen_btn = gr.Button("Generate quiz", variant="primary")
                    quiz_msg = gr.Markdown()
                    quiz_state = gr.State(None)
                    radios = [gr.Radio(choices=[], visible=False, label="") for _ in range(MAX_Q)]
                    submit = gr.Button("Submit answers", variant="primary", visible=False)
                    score_card = gr.HTML()
                    review = gr.Markdown()
                    history_md = gr.Markdown()

    # wiring
    pdf.change(load_pdf, pdf, status)
    box.submit(ask, [box, chat, model], [box, chat])
    send.click(ask, [box, chat, model], [box, chat])
    clear.click(lambda: [], None, chat)
    sum_btn.click(summarize, [style, model], sum_out)
    gen_btn.click(gen_quiz, [n_q, diff, model], [quiz_state, quiz_msg, submit, score_card, review] + radios)
    submit.click(grade, [quiz_state] + radios, [score_card, review, history_md])

demo.queue().launch(share=True, debug=False)
