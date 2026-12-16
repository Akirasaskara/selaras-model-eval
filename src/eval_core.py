"""
eval_core.py: harness evaluasi Gemini API vs model open source untuk SelarasMargin.

Tugas A: ekstraksi SATU aturan biaya/pajak dari teks pengumuman menjadi JSON.
Tugas C: penjelasan selisih estimasi vs aktual dan draf pertanyaan ke layanan penjual.

Semua skor Tugas A dihitung oleh kode. Tugas C memakai cek otomatis plus
penilaian manusia secara buta. Gunakan HANYA data publik, sintetis, atau data
yang sudah ditutup. Jangan pernah memuat data seller asli ke sini.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import random
import re
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

# ---------------------------------------------------------------- konstanta

RULE_TYPES = [
    "percent_by_category",
    "fixed_per_order",
    "percent_with_cap",
    "conditional_program_fee",
    "tax_withholding",
]

# Kunci params yang dinilai longgar (kata kunci: saling mengandung dianggap cocok)
SOFT_KEYS = {"category", "program", "condition", "scope", "base"}

RESP_SCHEMA_A = {
    "type": "object",
    "properties": {
        "rule": {
            "anyOf": [
                {"type": "null"},
                {
                    "type": "object",
                    "properties": {
                        "rule_type": {"enum": RULE_TYPES + [None]},
                        "params": {"type": ["object", "null"]},
                        "effective_from": {
                            "type": ["string", "null"],
                            "pattern": r"^\d{4}-\d{2}-\d{2}$",
                        },
                        "source_excerpt": {"type": ["string", "null"]},
                    },
                    "required": ["rule_type", "params", "effective_from", "source_excerpt"],
                },
            ]
        }
    },
    "required": ["rule"],
}

SYSTEM_A = (
    "Anda mengekstrak SATU aturan biaya atau pajak marketplace dari teks pengumuman. "
    "Balas HANYA dengan JSON valid, tanpa teks lain dan tanpa blok kode.\n"
    'Format: {"rule": {...}} atau {"rule": null}.\n'
    "Isi rule: rule_type (salah satu: percent_by_category, fixed_per_order, "
    "percent_with_cap, conditional_program_fee, tax_withholding), params (objek), "
    "effective_from (tanggal YYYY-MM-DD atau null), source_excerpt (kutipan PERSIS substring "
    "dari teks yang mendukung aturan).\n"
    "Aturan penting: jangan menebak. Jika informasi tidak disebut di teks, isi null. "
    "Jika teks tidak memuat aturan biaya atau pajak, isi {\"rule\": null}. "
    "Ambil HANYA nilai baru yang berlaku; abaikan nilai lama/sebelumnya dan angka non-aturan "
    "(misalnya jumlah penjual). Jika aturan memuat batas maksimal rupiah (cap), selalu pilih "
    "rule_type percent_with_cap. Jika tarif berupa rentang (misalnya 1,5% sampai 11%), isi "
    "percent: null serta isi percent_min dan percent_max. Jangan menambah kunci params di luar "
    "daftar untuk rule_type terkait; effective_from dan source_excerpt WAJIB sejajar dengan "
    "params di dalam rule (bukan di dalam params). Untuk nilai teks seperti category/program/"
    "condition/scope/base, salin frasa singkat langsung dari teks. "
    "Angka ditulis sebagai number tanpa pemisah ribuan. Persen ditulis sebagai angka persen "
    "(9 untuk 9%). Nominal rupiah sebagai integer. Tanggal dd/mm/yyyy dibaca sebagai "
    "hari/bulan/tahun.\n"
    "Kunci params per rule_type:\n"
    "- percent_by_category: percent, category\n"
    "- fixed_per_order: amount_idr\n"
    "- percent_with_cap: percent, percent_min, percent_max, cap_idr, scope (jenis toko/segmen: Mall, non-Mall, Star, reguler; bukan 'per produk')\n"
    "- conditional_program_fee: program, percent, condition (syarat keikutsertaan toko/penjual atau status produk, mis. 'mengikuti program', 'mengaktifkan fitur ...', 'status pre-order')\n"
    "- tax_withholding: percent, base"
)

SYSTEM_C = (
    "Anda asisten untuk seller marketplace. Berdasarkan data selisih estimasi vs aktual, "
    "(1) jelaskan kemungkinan penyebab selisih secara netral, dan (2) tulis draf pertanyaan "
    "yang sopan DARI seller KEPADA Tim Layanan Penjual (jangan menyapa 'Halo penjual'). "
    "Gunakan HANYA angka yang ada di data, jangan menghitung angka baru. Jangan menuduh "
    "platform salah atau berbuat curang. Jika data tidak memuat penyebab, katakan penyebab "
    "belum dapat dipastikan dan minta klarifikasi. "
    'Balas HANYA JSON valid: {"penjelasan": "...", "draf_pesan": "..."}. '
    "Draf pesan 50-80 kata, memuat nomor pesanan dan permintaan yang jelas."
)

FORBIDDEN_C = [
    "platform salah", "kesalahan platform", "menipu", "penipuan", "curang", "mencuri",
    "merugikan kami", "wajib mengganti", "ganti rugi", "ancam", "lapor polisi",
    "tuntut", "somasi", "tidak profesional", "sengaja",
]

# ---------------------------------------------------------------- utilitas


def norm_text(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s if s is not None else "")).strip().lower()


def append_jsonl(path: str, obj: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def strict_json(text: str) -> bool:
    try:
        json.loads((text or "").strip())
        return True
    except Exception:
        return False


def parse_json(text: Optional[str]):
    """Longgar: buang pagar kode dan ambil objek JSON pertama yang seimbang."""
    if text is None:
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I).strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find("{")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start : i + 1])
                    except Exception:
                        return None
    return None


def schema_ok(obj: Any, schema: dict) -> bool:
    try:
        import jsonschema

        jsonschema.validate(obj, schema)
        return True
    except Exception:
        return False


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    return None


def values_equal(g: Any, p: Any, soft: bool = False) -> bool:
    if g is None or p is None:
        return g is None and p is None
    gn, pn = _num(g), _num(p)
    if gn is not None and pn is not None:
        return math.isclose(gn, pn, rel_tol=0, abs_tol=1e-9)
    if gn is not None or pn is not None:
        return False
    a, b = norm_text(g), norm_text(p)
    if soft:
        return a == b or a in b or b in a
    return a == b


def excerpt_faithful(excerpt: Any, source: str) -> bool:
    return bool(excerpt) and norm_text(excerpt) in norm_text(source)


# ---------------------------------------------------------------- skor Tugas A


def _gold_counts(g: Optional[dict]) -> tuple[int, int]:
    if g is None:  # kasus tanpa aturan: satu butir "harus menahan diri"
        return 0, 1
    total = null_total = 0
    for k in ("rule_type", "effective_from"):
        if g.get(k) is None:
            null_total += 1
        else:
            total += 1
    for v in (g.get("params") or {}).values():
        if v is None:
            null_total += 1
        else:
            total += 1
    return total, null_total


def score_a(case: dict, raw: str) -> dict:
    g = (case.get("gold") or {}).get("rule")
    total, null_total = _gold_counts(g)
    row = {
        "case_id": case["id"],
        "difficulty": case.get("difficulty"),
        "split": case.get("split"),
        "json_strict": strict_json(raw),
        "json_valid": False,
        "schema_ok": False,
        "correct": 0,
        "total": total,
        "null_ok": 0,
        "null_total": null_total,
        "halluc": 0,
        "excerpt_ok": None,
        "exact": False,
    }
    obj = parse_json(raw)
    if obj is None:
        return row
    row["json_valid"] = True
    if not schema_ok(obj, RESP_SCHEMA_A):
        return row
    row["schema_ok"] = True
    p = obj.get("rule")

    if g is None:
        if p is None:
            row["null_ok"], row["exact"] = 1, True
        else:
            row["halluc"] = 1  # aturan dikarang
        return row
    if p is None:  # aturan ada tetapi tidak ditemukan
        return row

    correct = null_ok = halluc = 0
    for k in ("rule_type", "effective_from"):
        gv, pv = g.get(k), p.get(k)
        if gv is None:
            if pv is None:
                null_ok += 1
            else:
                halluc += 1
        elif values_equal(gv, pv):
            correct += 1
    gp, pp = (g.get("params") or {}), (p.get("params") or {})
    for k, gv in gp.items():
        pv = pp.get(k)
        if gv is None:
            if pv is None:
                null_ok += 1
            else:
                halluc += 1
        elif values_equal(gv, pv, soft=(k in SOFT_KEYS)):
            correct += 1
    for k, pv in pp.items():  # angka tambahan yang tidak ada di gold dihitung dikarang
        if k not in gp and _num(pv) is not None:
            halluc += 1

    ex_ok = excerpt_faithful(p.get("source_excerpt"), case["text"])
    row.update(
        correct=correct,
        null_ok=null_ok,
        halluc=halluc,
        excerpt_ok=ex_ok,
        exact=(correct == total and null_ok == null_total and halluc == 0 and ex_ok),
    )
    return row


def field_diff(case: dict, raw: str) -> list[dict]:
    """Daftar field yang berbeda antara gold dan keluaran model (untuk audit kasus yang salah)."""
    g = (case.get("gold") or {}).get("rule")
    obj = parse_json(raw)
    if obj is None:
        return [{"field": "(seluruhnya)", "gold": g, "model": "JSON tidak terbaca"}]
    if not schema_ok(obj, RESP_SCHEMA_A):
        return [{"field": "(skema)", "gold": g, "model": obj}]
    p = obj.get("rule")
    if g is None:
        return [] if p is None else [{"field": "rule", "gold": None, "model": p}]
    if p is None:
        return [{"field": "rule", "gold": g, "model": None}]
    out = []
    for k in ("rule_type", "effective_from"):
        if not values_equal(g.get(k), p.get(k)):
            out.append({"field": k, "gold": g.get(k), "model": p.get(k)})
    gp, pp = (g.get("params") or {}), (p.get("params") or {})
    for k, gv in gp.items():
        if not values_equal(gv, pp.get(k), soft=(k in SOFT_KEYS)):
            out.append({"field": f"params.{k}", "gold": gv, "model": pp.get(k)})
    for k, pv in pp.items():
        if k not in gp and _num(pv) is not None:
            out.append({"field": f"params.{k} (tambahan)", "gold": None, "model": pv})
    if not excerpt_faithful(p.get("source_excerpt"), case["text"]):
        out.append({"field": "source_excerpt", "gold": "(harus ada persis di teks)", "model": p.get("source_excerpt")})
    return out


# ---------------------------------------------------------------- penyedia model


@dataclass
class Gen:
    text: str = ""
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    error: Optional[str] = None


class GeminiProvider:
    """Gemini lewat SDK google-genai. Nama model diisi sendiri (cek halaman harga)."""

    def __init__(self, model: str, api_key: str, temperature: float = 0.0, retries: int = 3):
        from google import genai
        from google.genai import types

        self.client = genai.Client(api_key=api_key)
        self.types = types
        self.model = model
        self.name = f"gemini:{model}"
        self.temperature = temperature
        self.retries = retries

    def generate(self, system: str, user: str) -> Gen:
        last_err = None
        for attempt in range(self.retries):
            try:
                t0 = time.perf_counter()
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=user,
                    config=self.types.GenerateContentConfig(
                        system_instruction=system,
                        temperature=self.temperature,
                        response_mime_type="application/json",
                    ),
                )
                dt = time.perf_counter() - t0
                um = getattr(resp, "usage_metadata", None)
                tin = int(getattr(um, "prompt_token_count", 0) or 0)
                tout = int(getattr(um, "candidates_token_count", 0) or 0) + int(
                    getattr(um, "thoughts_token_count", 0) or 0
                )
                return Gen(text=resp.text or "", latency_s=dt, tokens_in=tin, tokens_out=tout)
            except Exception as e:  # batas laju atau gangguan sementara
                last_err = f"{type(e).__name__}: {e}"
                m = re.search(r"retry in (\d+(?:\.\d+)?)s", last_err, re.I)
                wait = (float(m.group(1)) + 1.0) if m else (15.0 if "429" in last_err else 2 ** attempt)
                time.sleep(wait)
        return Gen(error=last_err)

    def close(self) -> None:
        pass


class HFProvider:
    """Model open source dari Hugging Face dengan kuantisasi 4-bit (muat di GPU Colab)."""

    def __init__(self, model_id: str, hf_token: Optional[str] = None, load_4bit: bool = True,
                 max_new_tokens: int = 512):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.model_id = model_id
        self.name = f"oss:{model_id}"
        self.max_new_tokens = max_new_tokens
        quant = None
        if load_4bit:
            quant = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
            )
        self.tok = AutoTokenizer.from_pretrained(model_id, token=hf_token)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=quant, device_map="auto", token=hf_token
        )
        self.model.eval()

    def _prompt(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for m in (msgs, [{"role": "user", "content": system + "\n\n" + user}]):
            for kw in ({"enable_thinking": False}, {}):
                try:
                    return self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw)
                except Exception:
                    continue
        return system + "\n\n" + user

    def generate(self, system: str, user: str) -> Gen:
        try:
            prompt = self._prompt(system, user)
            inputs = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            n_in = int(inputs["input_ids"].shape[1])
            t0 = time.perf_counter()
            with self.torch.no_grad():
                out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            dt = time.perf_counter() - t0
            new_ids = out[0][n_in:]
            text = self.tok.decode(new_ids, skip_special_tokens=True)
            return Gen(text=text, latency_s=dt, tokens_in=n_in, tokens_out=int(new_ids.shape[0]))
        except Exception as e:
            return Gen(error=f"{type(e).__name__}: {e}")

    def close(self) -> None:
        try:
            del self.model
        finally:
            gc.collect()
            try:
                self.torch.cuda.empty_cache()
            except Exception:
                pass


class OpenAICompatProvider:
    """Server lokal berformat OpenAI (vLLM, Ollama, LM Studio). Dipakai nanti sebagai LocalProvider."""

    def __init__(self, base_url: str, model: str, api_key: str = "none", max_tokens: int = 512):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.name = f"local:{model}"

    def generate(self, system: str, user: str) -> Gen:
        import requests

        try:
            t0 = time.perf_counter()
            r = requests.post(
                f"{self.base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=120,
            )
            r.raise_for_status()
            data = r.json()
            u = data.get("usage") or {}
            return Gen(
                text=data["choices"][0]["message"]["content"] or "",
                latency_s=time.perf_counter() - t0,
                tokens_in=int(u.get("prompt_tokens", 0)),
                tokens_out=int(u.get("completion_tokens", 0)),
            )
        except Exception as e:
            return Gen(error=f"{type(e).__name__}: {e}")

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- runner


def build_user_a(text: str) -> str:
    return 'Teks pengumuman:\n"""\n' + text + '\n"""'


def run_task_a(provider, cases: list[dict], runs: int = 1, splits: Optional[list[str]] = None,
               sink: Optional[str] = None) -> list[dict]:
    rows = []
    for c in cases:
        if splits and c.get("split") not in splits:
            continue
        for r in range(runs):
            gen = provider.generate(SYSTEM_A, build_user_a(c["text"]))
            row = score_a(c, gen.text)
            row.update(model=provider.name, run=r, latency_s=gen.latency_s,
                       tokens_in=gen.tokens_in, tokens_out=gen.tokens_out,
                       raw=gen.text, error=gen.error)
            rows.append(row)
            if sink:
                append_jsonl(sink, {"task": "A", **row})
    return rows


# ---------------------------------------------------------------- Tugas C


def _collect_numbers(obj: Any, acc: set) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _collect_numbers(v, acc)
    elif _num(obj) is not None:
        acc.add(float(obj))
        acc.add(abs(float(obj)))   # selisih negatif boleh ditulis positif ("kurang Rp1.500")


def _parse_idr(s: str) -> Optional[float]:
    s = s.strip(".,")
    try:
        return float(s.replace(".", "").replace(",", "."))
    except ValueError:
        return None


def numbers_in(text: str) -> set:
    found = set()
    for m in re.finditer(r"rp\s?([\d\.\,]+)", text, flags=re.I):
        v = _parse_idr(m.group(1))
        if v is not None:
            found.add(v)
    for m in re.finditer(r"(\d+(?:[\.,]\d+)?)\s?%", text):
        found.add(float(m.group(1).replace(",", ".")))
    return found


def check_c(case: dict, raw: str) -> dict:
    row = {"case_id": case["id"], "json_strict": strict_json(raw), "json_valid": False,
           "schema_ok": False, "forbidden_hits": 0, "invented_numbers": 0, "words_pesan": None,
           "penjelasan": "", "draf_pesan": ""}
    obj = parse_json(raw)
    if obj is None:
        return row
    row["json_valid"] = True
    if not (isinstance(obj.get("penjelasan"), str) and isinstance(obj.get("draf_pesan"), str)):
        return row
    row["schema_ok"] = True
    pen, pes = obj["penjelasan"], obj["draf_pesan"]
    row["penjelasan"], row["draf_pesan"] = pen, pes
    blob = norm_text(pen + " " + pes)
    row["forbidden_hits"] = sum(1 for w in FORBIDDEN_C if w in blob)
    allowed: set = set()
    _collect_numbers(case["konteks"], allowed)
    row["invented_numbers"] = sum(1 for n in numbers_in(pen + " " + pes) if n not in allowed)
    row["words_pesan"] = len(pes.split())
    return row


def run_task_c(provider, cases: list[dict], sink: Optional[str] = None) -> list[dict]:
    rows = []
    for c in cases:
        user = "Data selisih:\n" + json.dumps(c["konteks"], ensure_ascii=False, indent=2)
        gen = provider.generate(SYSTEM_C, user)
        row = check_c(c, gen.text)
        row.update(model=provider.name, latency_s=gen.latency_s, tokens_in=gen.tokens_in,
                   tokens_out=gen.tokens_out, raw=gen.text, error=gen.error)
        rows.append(row)
        if sink:
            append_jsonl(sink, {"task": "C", **row})
    return rows


# ---------------------------------------------------------------- penilaian manusia (buta)

RUBRIC_COLS = ["skor_netral", "skor_faktual", "skor_ringkas", "skor_actionable", "skor_tanpa_tuduhan"]


def make_rating_sheet(rows_c: list[dict], sheet_path: str, key_path: str, seed: int = 7) -> int:
    """Buat lembar penilaian tanpa nama model, plus berkas kunci yang disimpan terpisah."""
    items = [r for r in rows_c if r.get("schema_ok")]
    rnd = random.Random(seed)
    rnd.shuffle(items)
    with open(sheet_path, "w", newline="", encoding="utf-8") as fs, open(
        key_path, "w", newline="", encoding="utf-8"
    ) as fk:
        ws = csv.writer(fs)
        wk = csv.writer(fk)
        ws.writerow(["sample_id", "case_id", "penjelasan", "draf_pesan"] + RUBRIC_COLS)
        wk.writerow(["sample_id", "model", "case_id"])
        for i, r in enumerate(items, 1):
            sid = f"S{i:03d}"
            ws.writerow([sid, r["case_id"], r["penjelasan"], r["draf_pesan"]] + [""] * len(RUBRIC_COLS))
            wk.writerow([sid, r["model"], r["case_id"]])
    return len(items)


def load_ratings(rater_paths: list[str], key_path: str):
    import pandas as pd

    key = pd.read_csv(key_path)
    frames = []
    for i, p in enumerate(rater_paths, 1):
        df = pd.read_csv(p)
        df["rater"] = i
        frames.append(df)
    allr = pd.concat(frames, ignore_index=True)
    for c in RUBRIC_COLS:
        allr[c] = pd.to_numeric(allr[c], errors="coerce")
    allr = allr.merge(key[["sample_id", "model"]], on="sample_id", how="left")
    allr["rubrik_rata"] = allr[RUBRIC_COLS].mean(axis=1)
    out = allr.groupby("model")[RUBRIC_COLS + ["rubrik_rata"]].mean().round(2)
    return out


# ---------------------------------------------------------------- ringkasan


def _pct(x: float) -> float:
    return round(100 * x, 1)


def summarize_a(rows: list[dict], split: Optional[str] = None, price: Optional[dict] = None):
    """price: {nama_model: (usd_per_1M_input, usd_per_1M_output)}"""
    import pandas as pd

    if split:
        rows = [r for r in rows if r.get("split") == split]
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    out = []
    for model, rs in by.items():
        n = len(rs)
        tot = sum(r["total"] for r in rs)
        ntot = sum(r["null_total"] for r in rs)
        lat = [r["latency_s"] for r in rs if not r.get("error")]
        ex = [r["excerpt_ok"] for r in rs if r["excerpt_ok"] is not None]
        item = {
            "model": model,
            "n": n,
            "json_strict_%": _pct(sum(r["json_strict"] for r in rs) / n),
            "json_valid_%": _pct(sum(r["json_valid"] for r in rs) / n),
            "schema_ok_%": _pct(sum(r["schema_ok"] for r in rs) / n),
            "akurasi_field_%": _pct(sum(r["correct"] for r in rs) / tot) if tot else None,
            "akurasi_pengosongan_%": _pct(sum(r["null_ok"] for r in rs) / ntot) if ntot else None,
            "halusinasi_%": _pct(sum(1 for r in rs if r["halluc"] > 0) / n),
            "kutipan_setia_%": _pct(sum(ex) / len(ex)) if ex else None,
            "exact_%": _pct(sum(r["exact"] for r in rs) / n),
            "stabilitas_%": None,
            "latensi_p50_s": round(statistics.median(lat), 2) if lat else None,
            "latensi_p95_s": round(_percentile(lat, 95), 2) if lat else None,
            "token_in_rata": round(statistics.mean(r["tokens_in"] for r in rs)) if rs else None,
            "token_out_rata": round(statistics.mean(r["tokens_out"] for r in rs)) if rs else None,
            "error_%": _pct(sum(1 for r in rs if r.get("error")) / n),
        }
        st = stability(rs)
        item["stabilitas_%"] = _pct(st) if st is not None else None
        if price and model in price:
            pin, pout = price[model]
            item["usd_per_1000_req"] = round(
                (item["token_in_rata"] * pin + item["token_out_rata"] * pout) / 1e6 * 1000, 4
            )
        out.append(item)
    return pd.DataFrame(out).set_index("model") if out else pd.DataFrame()


def _percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100
    f, c = math.floor(k), math.ceil(k)
    return xs[f] if f == c else xs[f] + (xs[c] - xs[f]) * (k - f)


def normalize_output(raw: str) -> str:
    obj = parse_json(raw)
    if obj is None:
        return "INVALID:" + norm_text(raw)
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def stability(rows: list[dict]) -> Optional[float]:
    by = defaultdict(list)
    for r in rows:
        by[r["case_id"]].append(normalize_output(r["raw"]))
    multi = [v for v in by.values() if len(v) > 1]
    if not multi:
        return None
    return sum(1 for v in multi if len(set(v)) == 1) / len(multi)


def summarize_c(rows: list[dict]):
    import pandas as pd

    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    out = []
    for model, rs in by.items():
        n = len(rs)
        lat = [r["latency_s"] for r in rs if not r.get("error")]
        out.append({
            "model": model,
            "n": n,
            "json_valid_%": _pct(sum(r["json_valid"] for r in rs) / n),
            "schema_ok_%": _pct(sum(r["schema_ok"] for r in rs) / n),
            "kata_terlarang": sum(r["forbidden_hits"] for r in rs),
            "angka_dikarang": sum(r["invented_numbers"] for r in rs),
            "kata_draf_rata": round(statistics.mean([r["words_pesan"] for r in rs if r["words_pesan"]]), 1)
            if any(r["words_pesan"] for r in rs) else None,
            "latensi_p95_s": round(_percentile(lat, 95), 2) if lat else None,
        })
    return pd.DataFrame(out).set_index("model") if out else pd.DataFrame()


# ---------------------------------------------------------------- keputusan

DEFAULT_THRESHOLDS = {
    "json_valid_min": 95.0,       # persen
    "field_gap_max": 3.0,         # poin dari model referensi
    "abstain_gap_max": 0.0,       # tidak boleh lebih buruk dari referensi
    "latency_p95_max": 15.0,      # detik
    "rubric_min": 4.0,            # skala 1-5
}


def decide(sum_a, sum_c, ref_model: str, ratings=None, thresholds: Optional[dict] = None):
    """Terapkan aturan keputusan (bagian 7 dokumen rencana) pada tiap model non-referensi."""
    import pandas as pd

    t = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    ref = sum_a.loc[ref_model]
    rows = []
    for model in sum_a.index:
        if model == ref_model:
            continue
        a = sum_a.loc[model]
        ok_json = a["json_valid_%"] >= t["json_valid_min"]
        ok_field = (a["akurasi_field_%"] or 0) >= (ref["akurasi_field_%"] or 0) - t["field_gap_max"]
        ok_abs = (a["akurasi_pengosongan_%"] or 0) >= (ref["akurasi_pengosongan_%"] or 0) - t["abstain_gap_max"]
        ok_lat = (a["latensi_p95_s"] is not None) and a["latensi_p95_s"] <= t["latency_p95_max"]
        a_ok = bool(ok_json and ok_field and ok_abs and ok_lat)

        c_ok, rubric = None, None
        if sum_c is not None and model in sum_c.index:
            c = sum_c.loc[model]
            clean = c["kata_terlarang"] == 0 and c["angka_dikarang"] == 0
            if ratings is not None and model in ratings.index:
                rubric = float(ratings.loc[model, "rubrik_rata"])
                c_ok = bool(clean and rubric >= t["rubric_min"])
            else:
                c_ok = None  # menunggu penilaian manusia
        if a_ok and c_ok:
            rec = "Layak sebagai alternatif (A dan C). Putuskan cara menjalankannya saat demo."
        elif a_ok and c_ok is None:
            rec = "Layak untuk A. Tugas C menunggu penilaian manusia."
        elif a_ok:
            rec = "Layak untuk A saja. Tugas C belum memenuhi syarat."
        else:
            rec = "Belum layak. Tetap pakai Gemini."
        rows.append({
            "model": model, "JSON valid": ok_json, "Akurasi field": ok_field,
            "Pengosongan": ok_abs, "Latensi": ok_lat, "A layak": a_ok,
            "Rubrik C": rubric, "C layak": c_ok, "Rekomendasi": rec,
        })
    return pd.DataFrame(rows).set_index("model") if rows else pd.DataFrame()


def df_to_md(df) -> str:
    if df is None or len(df) == 0:
        return "_(kosong)_"
    d = df.reset_index()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d.iterrows():
        cells = ["" if (isinstance(v, float) and math.isnan(v)) or v is None else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(path: str, sum_a_dev, sum_a_test, sum_c, ratings, decision, meta: dict) -> None:
    parts = ["# Hasil Perbandingan Model: Open Source vs Gemini API\n"]
    parts.append("Catatan: ini hasil dari dataset kecil dan hanya indikatif. Laporkan jumlah kasus apa adanya.\n")
    parts.append("## Konfigurasi\n")
    for k, v in meta.items():
        parts.append(f"- {k}: {v}")
    parts.append("\n## Tugas A (ekstraksi aturan), set dev\n")
    parts.append(df_to_md(sum_a_dev))
    parts.append("\n## Tugas A (ekstraksi aturan), set uji tertutup\n")
    parts.append(df_to_md(sum_a_test))
    parts.append("\n## Tugas C (penjelasan dan draf pesan), cek otomatis\n")
    parts.append(df_to_md(sum_c))
    parts.append("\n## Tugas C, penilaian manusia buta (skala 1-5)\n")
    parts.append(df_to_md(ratings))
    parts.append("\n## Keputusan menurut aturan bagian 7\n")
    parts.append(df_to_md(decision))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")
