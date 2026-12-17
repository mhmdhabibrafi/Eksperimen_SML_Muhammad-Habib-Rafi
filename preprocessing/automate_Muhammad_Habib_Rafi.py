"""Deterministic text cleaning and leakage-safe stratified splitting."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def clean_text(value):
    if pd.isna(value):
        return ''
    value = unicodedata.normalize('NFKC', str(value))
    value = re.sub(r'<[^>]*>|\[(?:/?(?:b|i|u|url|img|quote|code|h[1-3])(?:=[^\]]*)?)\]', ' ', value, flags=re.I)
    return re.sub(r'\s+', ' ', value).strip()


def canonical(value):
    return re.sub(r'[^\w]+', ' ', value.casefold()).strip()


def preprocess(raw_path, output):
    raw_path, output = Path(raw_path), Path(output)
    raw = pd.read_csv(raw_path)
    required = {'review_text', 'voted_up', 'review_hash'}
    if not required.issubset(raw):
        raise ValueError(f'Missing columns: {required - set(raw)}')
    frame = pd.DataFrame({'text': raw.review_text.map(clean_text), 'label': pd.to_numeric(raw.voted_up, errors='coerce')})
    frame['key'] = frame.text.map(canonical)
    valid = frame.label.isin([0, 1]) & frame.key.str.count(r'\w+').ge(3)
    frame = frame.loc[valid].drop_duplicates('key').reset_index(drop=True)
    frame['label'] = frame.label.astype(int)
    trainval, test = train_test_split(frame, test_size=.2, stratify=frame.label, random_state=42)
    train, val = train_test_split(trainval, test_size=.125, stratify=trainval.label, random_state=42)
    subsets = {'train': train, 'validation': val, 'test': test}
    overlap = sum(len(set(a.key) & set(b.key)) for a,b in [(train,val),(train,test),(val,test)])
    assert overlap == 0
    output.mkdir(parents=True, exist_ok=True)
    summary = {'source_sha256': hashlib.sha256(raw_path.read_bytes()).hexdigest(), 'raw_rows':len(raw), 'clean_rows':len(frame), 'discarded_rows':len(raw)-len(frame), 'seed':42, 'target':'Steam recommendation voted_up', 'overlap_count':overlap, 'splits':{}}
    for name, data in subsets.items():
        data[['text','label']].to_csv(output / f'{name}.csv', index=False)
        summary['splits'][name] = {'rows':len(data), 'class_0':int(data.label.eq(0).sum()), 'class_1':int(data.label.eq(1).sum())}
    (output/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='dataset_raw/dataset_ulasan.csv')
    parser.add_argument('--output',default='preprocessing/dataset_preprocessing')
    args=parser.parse_args()
    print(json.dumps(preprocess(args.input,args.output),indent=2))
