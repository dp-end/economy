cd ~/Okul/Ekonomi/BIST-Proje
D=/Users/habib/Okul/Ekonomi/BIST-Proje/reports/eval_hoca_2026-12-02
for k in $(venv/bin/python -c "import json;print(' '.join(json.load(open('$D/questions.json'))))"); do
  q=$(venv/bin/python -c "import json;print(json.load(open('$D/questions.json'))['$k'])")
  grep -q "İz kaydı" $D/$k.txt 2>/dev/null && continue   # bitmiş soruyu atla
  venv/bin/python -m src.harness.question_mode --asof 2026-09-10 "$q" > $D/$k.txt 2>&1
done
echo done
