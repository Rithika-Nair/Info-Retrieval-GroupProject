## Exploration and Experiments

### Step 1: Inspecting Docs, Queries and QRels
#### DOCS

Fields:
* `id`: document ID
* `title`: document title
* `section`: TBD
* `contents`: contents of the document

```
{'id': '64499958-0000', 'title': 'Toyota Corolla Cross', 'section': [], 'contents': 'Infobox: name: Toyota Corolla Cross image: 2023 Toyota Corolla Cross XLE 4WD in Wind Chill Pearl, front left.jpg caption: 2023 Toyota Corolla Cross XLE 4WD (MXGA15, US) manufacturer: Toyota model_code: XG10 aka: Toyota Frontlander (China, GAC Toyota) Toyota Cross (Brunei) Toyota Corolla X SUV (Morocco) production: July 2020 – present model_years: 2022–present (North America) designer: border:none; padding:0; Kenichi Okamura (exterior design leader) Ken Billes, Shota Asano, Tokiko Hirai and Yukihiro Koide (exterior) Yoshiki Ito (interior design leader) Masamichi Kajita (interior) assembly: Japan: Toyota, Aichi (Takaoka plant); Ōhira, Miyagi (Miyagi Ohira plant) Thailand: Chachoengsao (TMT) Taiwan: Zhongli (Kuozui)'}
--------------------------------------------------------------------------------
{'id': '64499958-0001', 'title': 'Toyota Corolla Cross', 'section': [], 'contents': 'Infobox: Brazil: Sorocaba, São Paulo United States: Huntsville, Alabama (MTMUS) Malaysia: Bukit Raja (UMW) China: Tianjin (FAW Toyota); Guangzhou (GAC Toyota, Frontlander) South Africa: Prospecton (TSAM) Pakistan: Karachi (Toyota Indus) class: Compact crossover SUV (C) body_style: 5-door SUV layout: Front-engine, front-wheel-drive Front-engine, four-wheel-drive platform: TNGA: GA-C related: Toyota Corolla (E210) Toyota C-HR (AX10/50) "caradvice">Stevens Mike 9 July 2020 Toyota Corolla Cross SUV revealed, Australian launch due 2022 https://www.caradvice.com.au/864340/toyota-corolla-cross-suv-revealed-australian-launch-due-2022/ CarAdvice.com.au CarAdvice.com Australia 9 July 2020 9 July 2020 https://web.archive.org/web/20200709030346/https://www.caradvice.com.au/864340/toyota-corolla-cross-suv-revealed-australian-launch-due-2022/ live </ref> engine:'}
--------------------------------------------------------------------------------
{'id': '64499958-0002', 'title': 'Toyota Corolla Cross', 'section': [], 'contents': 'Infobox: Petrol: 1798 cc 2ZR-FE/2ZR-FAE I4 (ZSG10) 1986 cc M20A-FKS I4 (MXGA10/15; Japan and North America) 1986 cc M20C-FKS I4 (MXGA10; Frontlander) 1986 cc M20E-FKS I4 (MXGA10; China) Petrol flex-fuel: 1798 cc 2ZR-FBE I4 (ZSG10; Thailand) 1986 cc M20A-FKB I4 (MXGA10; Brazil) Petrol hybrid: 1798 cc 2ZR-FXE I4 (ZVG10/11/13/15/16) 1986 cc M20A-FXS I4 (MXGH10/15; Europe) 1987 cc M20F-FXS I4 (MXGH10; Frontlander) 1987 cc M20G-FXS I4 (MXGH10; China) motor: border:none; padding:0; AC synchronous (hybrid models): 1.8 L hybrid: 1NM (front); 1MM (rear) 2.0 L hybrid: 5NM (front); 4NM (rear)'}
--------------------------------------------------------------------------------
```

#### QUERIES

Fields:
* `id`: query ID
* `question`: query question
* `answer`: query answer
* `canary`: TBD

```
{'id': '1_Q3345345_P2132-P2131', 'question': 'What was the average nominal GDP per capita in 2021 (in euros) of the two Latvian municipalities with the highest nominal GDP per capita among those whose 2021 nominal GDP was at least that of Kuldīga Municipality?', 'answer': '26832.0', 'canary': ''}
```

#### QRELS

Fields:
* `query_id`: query ID
* `iteration`: TBD
* `doc_id`: document ID
* `relevance`: relevance of document to query
* `canary`: TBD

```
{'query_id': '1_Q3345345_P2132-P2131', 'iteration': '0', 'doc_id': '22089695-0001', 'relevance': 1, 'canary': ''}
```

### Step 2: Build Sample Corpus for Experiments

```
# Randomly select 10 queries
sample_queries = queries.shuffle(seed=42).select(range(10))

for query in sample_queries:
    print(query)

# Get relevant document IDs for the sample queries above
sample_qrels_doc_ids = []

for query in sample_queries:
  relevant_doc_ids = qrels.filter(
      lambda x: x["query_id"] == query["id"]
      )["doc_id"]
  sample_qrels_doc_ids.append(list(relevant_doc_ids))

# Flatten the sample_qrels_doc_ids and get unique doc_ids
unique_doc_ids = set(doc_id for query_docs in sample_qrels_doc_ids
    for doc_id in query_docs
)

# Build sample corpus
sample_corpus = wiki1_corpus.filter(
    lambda x: x["id"] in unique_doc_ids
)

from datasets import Dataset

sample_docs = list(sample_corpus)

sample_corpus = Dataset.from_list(sample_docs)

```

