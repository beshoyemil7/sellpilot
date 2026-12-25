# تشغيل المشروع

1. فك `archive.zip` وحط `online_retail_II.csv` في فولدر `backend/data/`.
2. الباك إند (أول مرة):

```bash
cd backend
python -m venv venv
venv\Scripts\activate            # Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
python -m scripts.setup_data data/online_retail_II.csv
uvicorn app.main:app --reload
```

3. الفرونت إند (في تيرمنال تاني):

```bash
cd Frontend
npm install
npm run dev
```

افتح http://localhost:5173

- من غير ملف `.env` الباك بيستخدم SQLite (`backend/sellpilot.db`). لو عايز PostgreSQL حط `DB_USER` و`DB_PASSWORD` و`DB_NAME` في `backend/.env`.
- لو قاعدة البيانات فيها طلبات قديمة، ضيف `--reset` (بيمسح الجداول كلها ويحمّل من جديد).
- ملفات Olist القديمة (`Dataset/` و`src/` و`Member3_.../` و`reports/` و`docs/` والنوتبوكس) متسابة زي ما هي، والتطبيق الجديد مش بيعتمد على داتاها.
