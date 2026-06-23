"""
Lab 02: LLM Basics — invoke, temperature, stream, history
===========================================================
เป้าหมาย: ฝึกเรียกใช้ LLM ผ่าน Python ทุกรูปแบบ

วิธีรัน (Windows PowerShell):
    uv run python lab_02_llm_basics.py

สิ่งที่จะได้ฝึก:
    1. OllamaLLM.invoke() — basic call
    2. Temperature — เห็นความต่างของ deterministic vs creative
    3. ChatOllama + SystemMessage — role-based conversation
    4. PromptTemplate + LCEL chain — reusable prompt pattern
    5. Streaming — real-time output
    6. Conversation history — stateful chat loop

ข้อกำหนด:
    - ใช้ model qwen2.5-coder:7b
    - temperature=0 สำหรับ coding tasks
    - Ollama ต้องรันอยู่: ollama serve

══════════════════════════════════════════════════════════════════
  วิธีรัน Lab นี้  —  อ่านก่อนทุกครั้ง!
══════════════════════════════════════════════════════════════════

  ❗  uv environment อยู่ที่ folder  coding-assistant/
      ที่สร้างไว้ตอน Session 01 — ต้องรันจาก folder นั้นเสมอ

  ┌─ Windows PowerShell ───────────────────────────────────────┐
  │                                                            │
  │  # Step 0 — ตั้งค่า terminal ให้รองรับภาษาไทย (UTF-8)      │
  │  chcp 65001                                                │
  │                                                            │
  │  # Step 1 — ไปที่ project folder (สร้างใน Session 01)      │
  │  cd C:/Users/<your-name>/coding-assistant                  │
  │                                                            │
  │  # Step 2 — sync packages (ครั้งแรก หรือหลัง git pull)     │
  │  uv sync                                                   │
  │                                                            │
  │  # Step 3 — รัน lab ด้วย relative path                     │
  │  uv run python ../session_XX_name/lab/lab_XX_name.py       │
  │                                                            │
  │  ── หรือ copy ไฟล์นี้ไปใน coding-assistant/ แล้วรัน ──    │
  │  copy "path/to/lab_XX.py" .                                │
  │  uv run python lab_XX.py                                   │
  └────────────────────────────────────────────────────────────┘

  Packages ที่มีอยู่แล้วจาก Session 01  (uv sync จะดึงมาให้อัตโนมัติ):
    langchain-ollama    langchain-community    langchain-core
    faiss-cpu           kuzu                   streamlit
    rank-bm25           networkx               pypdf

  ถ้าเจอ ModuleNotFoundError:
    uv add <package-name>          # ติดตั้งเพิ่มได้เสมอ

  Ollama ต้องรันค้างไว้ตลอด (เปิด terminal แยก):
    ollama serve                   # เปิดทิ้งไว้
    ollama list                    # ตรวจสอบว่ามี qwen2.5-coder:7b และ nomic-embed-text

══════════════════════════════════════════════════════════════════
"""
# ─── encoding fix (Windows terminal) ────────────────────────────────────────
# วัตถุประสงค์: ป้องกัน UnicodeEncodeError เมื่อ print ภาษาไทยบน Windows
import sys, io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
elif hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')



# ─── imports ──────────────────────────────────────────────────────────────────
# วัตถุประสงค์: import ทุก library ที่จำเป็นสำหรับ lab นี้
from langchain_ollama import OllamaLLM, ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate
import sys

# ─── constants ────────────────────────────────────────────────────────────────
# วัตถุประสงค์: กำหนดค่าคงที่ไว้ที่เดียว ง่ายต่อการเปลี่ยนแปลง
MODEL_NAME = "qwen2.5-coder:14b"
DEFAULT_TEMP = 0

def section_header(title: str):
    """แสดง header แบ่งแต่ละ section ให้อ่านง่าย"""
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}")


# =============================================================================
# PART 1: Basic LLM Invoke
# =============================================================================
# Part นี้เราจะทดสอบ .invoke() ซึ่งเป็น simplest interface กับ LLM
# .invoke() ส่ง prompt และ block รอจน response ครบ จึง return
# เหมาะสำหรับ: code generation, Q&A ที่ไม่ต้องการ real-time output

section_header("Part 1: Basic LLM Invoke")

# TODO 1 (Easy): สร้าง OllamaLLM และ invoke prompt
# ────────────────────────────────────────────────────────────────────────────
# บริบท: เราต้องการ LLM ที่ต่อกับ qwen2.5-coder:7b บน Ollama local
# สิ่งที่ต้องทำ:
#   1. สร้าง OllamaLLM instance (model=MODEL_NAME, temperature=DEFAULT_TEMP)
#   2. เรียก .invoke() พร้อม prompt ด้านล่าง
#   3. print response ที่ได้
# ผลลัพธ์ที่คาดหวัง: Python function พร้อม docstring และ comment


prompt_1 = "Write a Python function that checks if a string is a palindrome. Include docstring and example."
# # เขียน code ที่นี่:
llm = OllamaLLM(model = MODEL_NAME)
response = llm.invoke(prompt_1)
print(response)
raise NotImplementedError("TODO 1: สร้าง OllamaLLM และ invoke prompt_1")


# =============================================================================
# PART 2: Temperature Experiment
# =============================================================================
# Part นี้เราจะเห็นด้วยตาว่า temperature ส่งผลต่อ output อย่างไร
# temperature=0.0 → deterministic (ตอบเหมือนกันทุกครั้ง)
# temperature=1.0 → creative (ตอบต่างกันทุกครั้ง)
# สำหรับ coding tasks: ใช้ temperature=0 เสมอเพื่อผล reproducible

section_header("Part 2: Temperature Experiment")

# TODO 2 (Easy): ทดลอง temperature 3 ค่า
# ────────────────────────────────────────────────────────────────────────────
# บริบท: เราต้องการเห็นความแตกต่างของ output เมื่อเปลี่ยน temperature
# สิ่งที่ต้องทำ:
#   1. Loop ผ่าน temperatures = [0.0, 0.5, 1.0]
#   2. สร้าง OllamaLLM ด้วย temperature นั้นๆ
#   3. invoke prompt_2 และ print ผล พร้อม label "--- Temperature X ---"
# ผลลัพธ์ที่คาดหวัง: เห็นว่า 0.0 ตอบเหมือนกัน, 1.0 ตอบต่างกัน

prompt_2 = "Suggest a creative Python variable name for storing a user's date of birth"
temperatures = [0.0, 0.5, 1.0]

# เขียน code ที่นี่:
for temp in temperatures:
    llm = OllamaLLM(model = MODEL_NAME,temperatures = temp)
    response =  llm.invoke(prompt_2)
    print(f"Temperature : {temp}")
    print(response)
raise NotImplementedError("TODO 2: loop temperatures และ invoke")


# =============================================================================
# PART 3: ChatOllama + System Prompt
# =============================================================================
# Part นี้เราจะใช้ ChatOllama แทน OllamaLLM
# ข้อดีของ ChatOllama: รองรับ roles (system/user/AI)
# SystemMessage: กำหนด persona และ constraints ของ AI
# HumanMessage: input จาก user
# วัตถุประสงค์: ทดลอง system prompt ที่แตกต่างกันและสังเกตผลลัพธ์

section_header("Part 3: ChatOllama + System Prompt")

# TODO 3 (Medium): สร้าง ChatOllama และส่ง system + human messages
# ────────────────────────────────────────────────────────────────────────────
# บริบท: เราต้องการ code reviewer ที่มีบุคลิกเฉพาะ
# สิ่งที่ต้องทำ:
#   1. สร้าง ChatOllama (model=MODEL_NAME, temperature=DEFAULT_TEMP)
#   2. สร้าง list ของ messages: [SystemMessage(...), HumanMessage(...)]
#   3. invoke และ print response.content
# system_content: "You are a strict Python code reviewer focused on PEP 8 compliance.
#                  Always mention the specific PEP 8 rule that is violated."
# human_content: ดูจาก code_to_review ด้านล่าง
# ผลลัพธ์ที่คาดหวัง: critique ที่ระบุ PEP 8 violations พร้อมชื่อ rule

system_content = (
    "You are a strict Python code reviewer focused on PEP 8 compliance. "
    "Always mention the specific PEP 8 rule that is violated."
)
code_to_review = """
def Calculate_Sum(NumberList):
    Total=0
    for x in NumberList:
        Total=Total+x
    return Total
"""

human_content = f"Review this Python code for PEP 8 issues:\n```python{code_to_review}```"

# เขียน code ที่นี่:
llm = ChatOllama(model=MODEL_NAME, temperature=DEFAULT_TEMP)
message = [
    system_content,code_to_review,human_content
]
response = llm.invoke(message)
print(response)
raise NotImplementedError("TODO 3: สร้าง ChatOllama และส่ง system+human messages")



# =============================================================================
# PART 4: PromptTemplate + LCEL Chain
# =============================================================================
# Part นี้เราจะใช้ PromptTemplate เพื่อสร้าง reusable prompt pattern
# LCEL (LangChain Expression Language) ใช้ | operator เชื่อม components
# เหมือน Unix pipe: template | llm หมายถึง ส่ง output ของ template ไปยัง llm
# ข้อดี: Composable, readable, ง่ายต่อการ extend

section_header("Part 4: PromptTemplate + LCEL Chain")

# TODO 4 (Medium): สร้าง PromptTemplate และ LCEL chain
# ────────────────────────────────────────────────────────────────────────────
# บริบท: เราต้องการ template ที่ reuse ได้สำหรับ coding tasks หลายภาษา
# สิ่งที่ต้องทำ:
#   1. สร้าง PromptTemplate จาก template_string ด้านล่าง
#   2. สร้าง OllamaLLM (model=MODEL_NAME, temperature=DEFAULT_TEMP)
#   3. สร้าง chain = template | llm
#   4. invoke chain ด้วย task_inputs แต่ละ dict ใน list
#   5. print ผลแต่ละ task พร้อม header
# ผลลัพธ์ที่คาดหวัง: code snippets สำหรับแต่ละ language+task

template_string = (
    "You are a {language} programming expert.\n"
    "Task: {task}\n"
    "Requirements: Clean code, brief inline comments, no external libraries.\n"
    "Provide only the code, no explanation outside the code."
)
task_inputs = [
    {"language": "Python", "task": "Write a function to find the GCD of two numbers"},
    {"language": "Python", "task": "Write a function to flatten a nested list"},
]
# เขียน code ที่นี่:
temp = PromptTemplate.from_template(template_string)
llm = OllamaLLM(model=MODEL_NAME,temperature=DEFAULT_TEMP)
chain = temp | llm
result1 = chain.invoke(task_inputs[0])
print(result1)
result2 = chain.invoke(task_inputs[1])
print(result2)
raise NotImplementedError("TODO 4: สร้าง PromptTemplate, chain, และ invoke")


# =============================================================================
# PART 5: Streaming Output
# =============================================================================
# Part นี้เราจะใช้ .stream() แทน .invoke()
# .stream() return generator ที่ yield ทีละ chunk (กลุ่ม tokens)
# ทำให้ user เห็น response ขณะที่ LLM กำลัง generate — UX ดีขึ้นมาก
# สำคัญ: ต้องใช้ flush=True ใน print() เพื่อบังคับ output ทันที

section_header("Part 5: Streaming Output")

# TODO 5 (Easy): ใช้ .stream() และ print ทีละ chunk
# ────────────────────────────────────────────────────────────────────────────
# บริบท: เราต้องการ real-time output สำหรับ explain task ที่ใช้เวลานาน
# สิ่งที่ต้องทำ:
#   1. สร้าง OllamaLLM (model=MODEL_NAME, temperature=DEFAULT_TEMP)
#   2. เรียก .stream() กับ prompt_5
#   3. iterate chunks และ print แต่ละ chunk ด้วย end="" และ flush=True
#   4. print newline เมื่อ stream เสร็จ
# ผลลัพธ์ที่คาดหวัง: เห็น text ปรากฏทีละส่วน ไม่รอจนครบ

prompt_5 = "Explain the difference between a list and a tuple in Python in 4 bullet points"

# เขียน code ที่นี่:
llm = OllamaLLM(model=MODEL_NAME,temperature=DEFAULT_TEMP)
for chunk in llm.stream(prompt_5):
    print(chunk,end="",flush=True)
raise NotImplementedError("TODO 5: ใช้ .stream() พร้อม flush=True")


# =============================================================================
# PART 6: Conversation History (Mini Chatbot)
# =============================================================================
# Part นี้เป็น advanced exercise — สร้าง interactive chatbot ที่ "จำ" บริบทได้
# LLM เป็น stateless: ทุก request เป็น independent
# เราจัดการ state เองโดย maintain conversation_history list
# Pattern: append HumanMessage → invoke(history) → append AIMessage
# ทำซ้ำในทุก turn จนกว่า user จะพิมพ์ 'quit'

section_header("Part 6: Conversation History")

# TODO 6 (Hard): สร้าง conversation loop ที่ maintain history
# ────────────────────────────────────────────────────────────────────────────
# บริบท: เราต้องการ Python tutor chatbot ที่จำบริบทข้าม turns ได้
# สิ่งที่ต้องทำ:
#   1. สร้าง ChatOllama (model=MODEL_NAME, temperature=DEFAULT_TEMP)
#   2. สร้าง conversation_history = [SystemMessage(content=system_msg)]
#   3. เขียน while True loop:
#      a. รับ input ด้วย input() พร้อม prompt "คุณ: "
#      b. ถ้าเป็น 'quit'/'q'/'exit' ให้ break
#      c. append HumanMessage(content=user_input) ไปยัง history
#      d. response = chat.invoke(conversation_history)
#      e. append AIMessage(content=response.content) ไปยัง history
#      f. print response.content พร้อม prefix "AI: "
#      g. print จำนวน messages ใน history ปัจจุบัน
# ผลลัพธ์ที่คาดหวัง: chatbot ที่ถามว่า "ฉันชื่ออะไร?" หลังบอกชื่อไป แล้วตอบถูก


llm = ChatOllama(model=MODEL_NAME,temperature=DEFAULT_TEMP)

system_msg = (
    "You are a Python programming tutor. "
    "Keep answers under 100 words. "
    "If a student seems stuck, give a short hint rather than the full answer."
)
conversation_history = [system_msg]
print("Python Tutor Chatbot — พิมพ์ 'quit' เพื่อออก")
print("ทดสอบ: บอกชื่อตัวเอง แล้วถามว่า 'ฉันชื่ออะไร' — AI ควรจำได้")
print("=" * 60)

while True:
    user_input = input("\nคุณ: ").strip()
    if user_input .lower() in ['quit','q']:
        break
    conversation_history.append(HumanMessage(content=user_input))
    respone = llm.invoke(conversation_history)
    conversation_history.append(AIMessage(content=respone.content))
    print(f"AI: {respone.content}")
# เขียน code ที่นี่:
raise NotImplementedError("TODO 6: สร้าง conversation history loop")
