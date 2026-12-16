"""
Uji offline harness evaluasi. Tidak butuh jaringan, kunci API, atau GPU.
Angka di sini TIDAK mewakili kualitas model apa pun; ini hanya menguji kode.
"""
import copy
import json
from pathlib import Path

import pandas as pd

import eval_core as E

DATA = Path(__file__).resolve().parent.parent / "data"
CASES_A = E.load_jsonl(str(DATA / "gold_a.jsonl"))
CASES_C = E.load_jsonl(str(DATA / "gold_c.jsonl"))


class MockProvider:
    """mode 'baik' menjawab benar; 'buruk' melakukan kesalahan khas model kecil."""

    def __init__(self, name, mode):
        self.name, self.mode = name, mode

    def close(self):
        pass

    def generate(self, system, user):
        if "Teks pengumuman" in user:
            return E.Gen(text=self._a(user), latency_s=0.5, tokens_in=200, tokens_out=80)
        return E.Gen(text=self._c(), latency_s=0.7, tokens_in=300, tokens_out=120)

    def _a(self, user):
        c = next(c for c in CASES_A if c["text"] in user)
        text, g = c["text"], c["gold"]["rule"]
        if g is None:
            if self.mode == "buruk":
                return json.dumps({"rule": {"rule_type": "fixed_per_order", "params": {"amount_idr": 0},
                                            "effective_from": None, "source_excerpt": text[:20]}})
            return '{"rule": null}'
        out = {"rule": copy.deepcopy({**g, "source_excerpt": text[:45]})}   # salin dalam: jangan ubah gold
        if self.mode == "buruk":
            if c["id"] == "a04":
                out["rule"]["params"]["cap_idr"] = 40000      # terkecoh angka lama
            if c["id"] == "a05":
                out["rule"]["effective_from"] = "2027-01-01"   # menebak tanggal
            if c["id"] == "a09":
                out["rule"]["effective_from"] = "2026-01-12"   # salah baca dd/mm
            if c["id"] == "a02":
                return "Tentu:\n```json\n" + json.dumps(out) + "\n```"
        return json.dumps(out)

    def _c(self):
        if self.mode == "buruk":
            return json.dumps({"penjelasan": "Platform salah menghitung dan menipu seller sebesar Rp9.999.",
                               "draf_pesan": "Kembalikan uang kami."})
        return json.dumps({
            "penjelasan": "Selisih kemungkinan berasal dari perubahan tarif atau pengaturan toko.",
            "draf_pesan": "Halo, mohon bantuan memeriksa pesanan terkait. Kami melihat selisih pada komponen "
                          "biaya dan ingin memastikan penyebabnya. Terima kasih."})


def _run():
    providers = [MockProvider("gemini:mock-ref", "baik"), MockProvider("oss:mock-buruk", "buruk"),
                 MockProvider("oss:mock-baik", "baik")]
    rows_a, rows_c = [], []
    for p in providers:
        rows_a += E.run_task_a(p, CASES_A, runs=2)
        rows_c += E.run_task_c(p, CASES_C)
    return rows_a, rows_c


def test_gold_sendiri_lolos_skor_sempurna():
    for c in CASES_A:
        g = c["gold"]["rule"]
        out = {"rule": None} if g is None else {"rule": {**g, "source_excerpt": c["text"][:40]}}
        assert E.score_a(c, json.dumps(out))["exact"], c["id"]


def test_ringkasan_dan_deteksi_kesalahan():
    rows_a, rows_c = _run()
    dev, test = E.summarize_a(rows_a, "dev"), E.summarize_a(rows_a, "test")
    sc = E.summarize_c(rows_c)
    assert dev.loc["gemini:mock-ref", "akurasi_field_%"] == 100.0
    assert dev.loc["oss:mock-buruk", "akurasi_field_%"] < 100.0
    assert dev.loc["oss:mock-buruk", "json_strict_%"] < 100.0   # pagar kode terdeteksi
    assert dev.loc["oss:mock-buruk", "json_valid_%"] == 100.0   # tetapi tetap terbaca
    assert test.loc["oss:mock-buruk", "halusinasi_%"] > 0       # aturan dikarang pada kasus tanpa aturan
    assert sc.loc["oss:mock-buruk", "kata_terlarang"] > 0
    assert sc.loc["oss:mock-buruk", "angka_dikarang"] > 0
    assert sc.loc["oss:mock-baik", "kata_terlarang"] == 0


def test_penilaian_buta_dan_keputusan(tmp_path):
    rows_a, rows_c = _run()
    dev = E.summarize_a(rows_a, "dev")
    sc = E.summarize_c(rows_c)
    sheet, key = tmp_path / "s.csv", tmp_path / "k.csv"
    E.make_rating_sheet(rows_c, str(sheet), str(key))
    assert "model" not in pd.read_csv(sheet).columns   # lembar tidak membocorkan nama model
    kk = pd.read_csv(key)
    raters = []
    for i in (1, 2):
        df = pd.read_csv(sheet)
        m = df.merge(kk, on="sample_id")
        for c in E.RUBRIC_COLS:
            df[c] = [2 if "buruk" in mod else 5 for mod in m["model"]]
        p = tmp_path / f"r{i}.csv"
        df.to_csv(p, index=False)
        raters.append(str(p))
    rat = E.load_ratings(raters, str(key))
    dec = E.decide(dev, sc, ref_model="gemini:mock-ref", ratings=rat)
    assert bool(dec.loc["oss:mock-baik", "A layak"]) is True
    assert bool(dec.loc["oss:mock-buruk", "A layak"]) is False
    out = tmp_path / "hasil.md"
    E.write_report(str(out), dev, None, sc, rat, dec, {"mode": "uji tiruan"})
    assert out.stat().st_size > 500


def test_selisih_negatif_boleh_ditulis_positif():
    c = {"id": "x", "konteks": {"nomor_pesanan": "ORD-1", "selisih_total_idr": -1500}}
    raw = json.dumps({"penjelasan": "Selisih Rp1.500 lebih rendah.", "draf_pesan": "Mohon cek ORD-1."})
    assert E.check_c(c, raw)["invented_numbers"] == 0
    raw2 = json.dumps({"penjelasan": "Selisih Rp9.999.", "draf_pesan": "Mohon cek ORD-1."})
    assert E.check_c(c, raw2)["invented_numbers"] == 1


def test_field_diff_menunjuk_field_yang_salah():
    c = next(c for c in CASES_A if c["id"] == "a04")
    g = c["gold"]["rule"]
    out = {"rule": copy.deepcopy({**g, "source_excerpt": c["text"][:45]})}
    assert E.field_diff(c, json.dumps(out)) == []
    out["rule"]["params"]["cap_idr"] = 40000
    d = E.field_diff(c, json.dumps(out))
    assert [x["field"] for x in d] == ["params.cap_idr"] and d[0]["gold"] == 60000
