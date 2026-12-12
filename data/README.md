# Put your documents here

Drop PDF / TXT / MD files in this folder (sub-folders are fine), then run `python ingest.py`.
Files named `README.*` are skipped by ingestion.

Suggested public sources (Government of India, freely available):

- Consumer Protection Act, 2019, English and Hindi texts: https://www.indiacode.nic.in (search "Consumer Protection Act, 2019")
- Consumer Protection (E-Commerce) Rules, 2020: https://consumeraffairs.nic.in
- Consumer Protection (Consumer Commission Procedure) Regulations / pecuniary jurisdiction notifications: https://consumeraffairs.nic.in
- National Consumer Helpline FAQs: https://consumerhelpline.gov.in

Tip: name files descriptively (e.g. `cpa_2019_en.pdf`, `cpa_2019_hi.pdf`); the file name is what users see in citations
and what `eval/questions.jsonl` refers to in its `source` field.
