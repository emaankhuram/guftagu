import json, sys, torch
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from app import answer, load_model

prompts = [
    "Explain evaporation in two sentences.",
    "urdu mein btayen",
    "پاکستان میں پانی بچانے کے تین طریقے بتائیں۔",
    "Translate into Urdu: The children are reading books.",
    "Translate into English: میری بہن کل لاہور جائے گی۔",
    "ایک جملے میں خلاصہ لکھیں۔ بارش کے باعث میچ رک گیا۔ دوپہر کو کھیل دوبارہ شروع ہوا۔",
    "Summarize in one sentence: The train left later than planned. It still arrived on time.",
    "اگر چھ تھیلوں میں پانچ پانچ سیب ہوں تو کل کتنے سیب ہوں گے؟",
    "Answer in English. Sara has 12 stamps. She gives 5 away and buys 2. How many stamps remain?",
    "Translate into Urdu: Do not open the gate until the bus stops.",
    "جمعرات کے دو دن بعد کون سا دن آتا ہے؟",
    "I put a green cup next to a red book. What color is the cup?",
    "And what color is the book?",
]
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model, tok = load_model(Path('runs/sft80'), device)
model.eval()
history = []
with open('checks.jsonl', 'w') as stream:
    for i, prompt in enumerate(prompts):
        reply = answer(model, tok, device, prompt, history if i in (1, 12) else [], 160)
        history = [dict(role='user',content=prompt),dict(role='assistant',content=reply)]
        print(json.dumps(dict(prompt=prompt,response=reply),ensure_ascii=False),file=stream,flush=True)
