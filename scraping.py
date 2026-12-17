"""Pengambilan ulasan publik Steam melalui API resmi, tanpa API key.
Dokumentasi: https://partner.steamgames.com/doc/webapi/IUserReviewsService
Data hanya untuk tugas pembelajaran. Jangan menyimpan identitas penulis.
"""
import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

APP_ID = 949230
API = 'https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/'
COLUMNS = ['review_hash', 'app_id', 'language', 'review_text', 'voted_up',
           'created_at_utc', 'scraped_at_utc']


def redact_text(value):
    """Samarkan alamat email, URL, mention, dan pola nomor telepon yang jelas."""
    value = re.sub(r'https?://\S+|www\.\S+', ' [URL] ', value, flags=re.I)
    value = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', ' [EMAIL] ', value)
    value = re.sub(r'(?<!\w)@[A-Za-z0-9_]{2,}', ' [USER] ', value)
    value = re.sub(r'(?<!\w)(?:\+\d{1,3}[ .-]?)?(?:\(?\d{2,4}\)?[ .-])\d{3,4}[ .-]\d{4}(?!\w)', ' [PHONE] ', value)
    return re.sub(r'\s+', ' ', value).strip()


def fetch_page(session, cursor, attempts=6):
    payload = {'appid': APP_ID, 'filter': 1, 'languages': ['english'],
               'cursor': cursor, 'review_type': 0, 'purchase_type': 1,
               'num_per_page': 100, 'filter_offtopic_activity': True}
    for attempt in range(attempts):
        try:
            response = session.get(API, params={'input_json': json.dumps(payload)}, timeout=40)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == attempts - 1:
                    response.raise_for_status()
                retry = response.headers.get('Retry-After', '')
                wait = max(10 * 2 ** attempt, int(retry) if retry.isdigit() else 0)
                print(f'HTTP {response.status_code}; jeda {wait} detik sebelum percobaan ulang.', flush=True)
                time.sleep(wait)
                continue
            response.raise_for_status()
            body = response.json()
            page = body.get('response', body)
            if not isinstance(page, dict) or not isinstance(page.get('reviews', []), list):
                raise ValueError('Struktur respons Steam tidak dikenali.')
            if 'reviews' not in page and 'query_summary' not in page:
                raise ValueError(f'Respons API tidak memuat daftar ulasan: {list(page)}')
            return page
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts - 1:
                raise
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError('Gagal mengambil halaman Steam.')


def make_row(review, scraped_at):
    rid = review.get('recommendationid')
    text = review.get('review')
    vote = review.get('voted_up')
    if rid is None or not isinstance(text, str) or review.get('language') != 'english' or not isinstance(vote, bool):
        return None
    text = redact_text(text)
    if len(text) < 2:
        return None
    created = review.get('timestamp_created')
    return {
        'review_hash': hashlib.sha256(f'{APP_ID}:{rid}'.encode()).hexdigest(),
        'app_id': APP_ID, 'language': 'english', 'review_text': text,
        'voted_up': int(vote),
        'created_at_utc': datetime.fromtimestamp(int(created), timezone.utc).isoformat() if created else '',
        'scraped_at_utc': scraped_at,
    }


def scrape_reviews(output='dataset_ulasan.csv', target=30000, delay=1.5, max_pages=450, session=None):
    """Ambil ulasan baru melalui pagination; CSV dan cursor disimpan per halaman."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_suffix('.checkpoint.json')
    if output.exists():
        old = pd.read_csv(output, dtype={'review_hash': str}, keep_default_na=False)
        if set(old.columns) != set(COLUMNS):
            raise ValueError('CSV sebelumnya tidak sesuai skema. Gunakan nama file lain.')
        if not old.empty and not old['app_id'].eq(APP_ID).all():
            raise ValueError('CSV sebelumnya berasal dari aplikasi berbeda.')
        seen = set(old['review_hash'])
    else:
        seen = set()
        pd.DataFrame(columns=COLUMNS).to_csv(output, index=False)
    cursor = '*'
    if checkpoint.exists() and seen:
        state = json.loads(checkpoint.read_text(encoding='utf-8'))
        if state.get('app_id') == APP_ID:
            cursor = state.get('cursor') or '*'
    if len(seen) >= target:
        print(f'Memakai kembali {len(seen):,} ulasan dari scraping sebelumnya.')
        return pd.read_csv(output, keep_default_na=False)
    owns_session = session is None
    session = session or requests.Session()
    if owns_session:
        session.headers.update({'User-Agent': 'EducationalSentimentAnalysis/1.0', 'Accept': 'application/json'})
    try:
        for page_number in range(1, max_pages + 1):
            page = fetch_page(session, cursor)
            reviews = page.get('reviews', [])
            if not reviews:
                print('Tidak ada halaman ulasan berikutnya.')
                break
            scraped_at = datetime.now(timezone.utc).isoformat()
            new_rows = []
            for review in reviews:
                row = make_row(review, scraped_at)
                if row and row['review_hash'] not in seen:
                    seen.add(row['review_hash'])
                    new_rows.append(row)
            if new_rows:
                pd.DataFrame(new_rows, columns=COLUMNS).to_csv(output, mode='a', header=False, index=False)
            next_cursor = page.get('cursor')
            if next_cursor:
                temp = checkpoint.with_suffix('.tmp')
                temp.write_text(json.dumps({'app_id': APP_ID, 'cursor': next_cursor, 'count': len(seen)}), encoding='utf-8')
                temp.replace(checkpoint)
            if page_number == 1 or page_number % 10 == 0 or len(seen) >= target:
                print(f'Halaman {page_number:03d} | {len(seen):,} ulasan unik', flush=True)
            if len(seen) >= target or not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
            time.sleep(max(delay, 1.0) if owns_session else delay)
    finally:
        if owns_session:
            session.close()
    result = pd.read_csv(output, keep_default_na=False).drop_duplicates('review_hash')
    result.to_csv(output, index=False)
    print(f'Tersimpan {len(result):,} ulasan nyata pada {output}')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='dataset_ulasan.csv')
    parser.add_argument('--target', type=int, default=30000)
    parser.add_argument('--delay', type=float, default=1.5)
    parser.add_argument('--max-pages', type=int, default=450)
    args = parser.parse_args()
    scrape_reviews(args.output, args.target, args.delay, args.max_pages)
