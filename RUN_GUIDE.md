# HUONG DAN CHAY DU AN (BAN TOI UU)

Tai lieu nay huong dan chay nhanh toan bo du an va demo app.
Du an da duoc toi uu de tranh loi permission/GUI va rut ngan thoi gian chay.

## 1) Mo thu muc du an

Thu muc goc:

    D:\BTL Học Máy\version1_hocmay

Neu ban dang chay ban copy ra Downloads:

    C:\Users\admin\Downloads\version1_hocmay_optimized

## 2) Mo truong Python

Su dung Python trong venv co san:

    D:\BTL Học Máy\venv\Scripts\python.exe

Neu ban copy ra Downloads thi van su dung cung interpreter tren.

## 3) Bien moi truong khuyen dung (Windows PowerShell)

Dat cac bien sau de tranh loi encoding, joblib, GUI matplotlib:

    $env:PYTHONUTF8=1
    $env:PYTHONIOENCODING='utf-8'
    $env:JOBLIB_MULTIPROCESSING='0'
    $env:MPLBACKEND='Agg'

## 4) Chay tung buoc

Chay lan luot:

    D:\BTL Học Máy\venv\Scripts\python.exe step5_evaluation.py
    D:\BTL Học Máy\venv\Scripts\python.exe step6a_improve.py
    D:\BTL Học Máy\venv\Scripts\python.exe step6b_ensemble.py
    D:\BTL Học Máy\venv\Scripts\python.exe step7_threshold.py
    D:\BTL Học Máy\venv\Scripts\python.exe step8_phobert.py

Ghi chu:
- Buoc 6a/6b/8 da duoc toi uu de chay nhanh (subset + giam tham so).
- Buoc 8 se SKIP train neu da co model PhoBERT.

Muon chay PhoBERT full (khong skip), set:

    $env:PHOBERT_FORCE_TRAIN='1'

## 5) Chay web app va thu

Chay app:

    D:\BTL Học Máy\venv\Scripts\python.exe app.py

Mo trinh duyet va truy cap:

    http://127.0.0.1:5000

## 6) Kiem tra ket qua dau ra

Ket qua luu o:

    outputs\results\
    outputs\figures\
    outputs\models\

## 7) Luu y

- Neu bi loi permission khi joblib: da dat JOBLIB_MULTIPROCESSING=0.
- Neu bi loi GUI matplotlib: da dat MPLBACKEND=Agg.
- Neu muon tu them mau text, co the mo app web va nhap truc tiep.

