"""Mengambil dan membersihkan data Kisan Call Centre."""
from pathlib import Path
import argparse, json, re, unicodedata, urllib.request
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'dataset'
SOURCE = 'https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts/resolve/be61ad3d8dda35b806d430b1225f0d823724dd03/data/train-00000-of-00001.parquet'
SEED = 42

def clean(text):
    text = unicodedata.normalize('NFKC', str(text)).casefold()
    text = re.sub(r'https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.[\w]+', ' ', text)
    text = re.sub(r'\+?\d[\d\s-]{8,}\d', ' ', text)
    text = ''.join(c if unicodedata.category(c)[0] in 'LMN' else ' ' for c in text)
    return ' '.join(text.split())

def prepare(path, target=60000):
    DATA.mkdir(exist_ok=True)
    raw = pd.read_parquet(path, columns=['QueryText', 'QueryType'])
    before = len(raw)
    df = raw.dropna().rename(columns={'QueryText':'text','QueryType':'label'}).copy()
    df['label'] = df.label.astype(str).str.strip().str.title()
    df = df[~df.label.isin(['', 'Unknown', 'Na', 'N/A', 'Other', 'Others', 'None', 'Nan']) & ~df.label.str.fullmatch(r'\d+(?:\.\d+)?')]
    df['text'] = df.text.map(clean)
    df = df[df.text.str.split().str.len().between(2, 150)]
    # Drop texts that have contradictory labels, then remove duplicate questions.
    conflicts = df.groupby('text').label.nunique()
    df = df[~df.text.isin(conflicts[conflicts > 1].index)].drop_duplicates('text')
    unique = len(df)
    labels = df.label.value_counts().head(8).index.tolist()
    df = df[df.label.isin(labels)]
    available = len(df)
    if available < 50000:
        raise ValueError(f'Only {available} valid unique rows; module requires 50,000.')
    if len(df) > target:
        df, _ = train_test_split(df, train_size=target, random_state=SEED, stratify=df.label)
    train, rest = train_test_split(df, test_size=.20, random_state=SEED, stratify=df.label)
    valid, test = train_test_split(rest, test_size=.50, random_state=SEED, stratify=rest.label)
    for name, part in [('train', train), ('valid', valid), ('test', test)]:
        part.to_csv(DATA / f'{name}.csv',index=False)
    assert not (set(train.text) & set(test.text) or set(train.text) & set(valid.text) or set(valid.text) & set(test.text))
    summary = {'raw_rows':before, 'unique_valid_rows':unique, 'top_8_available':available, 'rows_used':len(df),
               'split':{k:len(p) for k,p in [('train',train),('valid',valid),('test',test)]},
               'class_counts':{k:int(v) for k,v in df.label.value_counts().items()},'seed':SEED,'augmentation':'none'}
    (DATA/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    return summary

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=DATA/'raw.parquet')
    parser.add_argument('--rows',type=int,default=60000)
    args=parser.parse_args()
    if args.rows<50000: parser.error('Minimum 50,000 rows')
    if not args.source.exists():
        args.source.parent.mkdir(parents=True,exist_ok=True)
        print('Unduh dataset dari Hugging Face...',flush=True)
        urllib.request.urlretrieve(SOURCE,args.source)
    prepare(args.source,args.rows)
