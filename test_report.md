# Test Report - RAG Dataset Chatbot

> **Status: template.** The *Actual result*, *Grounded* and *Status* columns are filled in automatically
> when you run `python evaluate.py` (needs internet for the embedding model and `GROQ_API_KEY`).
> That command overwrites this file with the real results. Do not submit this template as-is.

| # | Type | User question | Expected result | Actual result | Grounded | Status |
|---|------|---------------|-----------------|---------------|:--------:|:------:|
| 1 | Factual | What courses are available? | Lists B.Tech branches, BBA, M.Tech, MBA and MCA | _run evaluate.py_ | - | - |
| 2 | Factual | What is the admission process? | Entrance exam, online application, counselling, document verification, fee payment | _run evaluate.py_ | - | - |
| 3 | Factual | What is the admission eligibility for Computer Science? | 10+2 with PCM, minimum 60% aggregate (55% reserved), valid JEE Main / GIT-CET score | _run evaluate.py_ | - | - |
| 4 | Factual | Does the college provide hostel facilities? | Yes, separate boys' and girls' hostels, 1,500 capacity | _run evaluate.py_ | - | - |
| 5 | Paraphrased | Which programs can students study? | Same course list as test 1 | _run evaluate.py_ | - | - |
| 6 | Paraphrased | Does the institution help students find jobs? | Training and Placement Cell: aptitude training, mock interviews, campus drives | _run evaluate.py_ | - | - |
| 7 | Paraphrased | Explain the admission procedure. | Same admission process as test 2 | _run evaluate.py_ | - | - |
| 8 | Factual | What is the hostel fee? | Rs. 75,000 (double sharing) / Rs. 95,000 (single) per year, mess included | _run evaluate.py_ | - | - |
| 9 | Factual | What scholarships are available? | Merit scholarships (50% / 25% waiver) and category concessions | _run evaluate.py_ | - | - |
| 10 | Factual | What facilities does the college offer? | Library, labs, sports complex, canteens, Wi-Fi, medical centre, auditorium, hostels, transport | _run evaluate.py_ | - | - |
| 11 | Paraphrased | How much do I have to pay each year for the B.Tech program? | Rs. 1,20,000 per year tuition | _run evaluate.py_ | - | - |
| 12 | Out-of-dataset | What is the weather today? | Fallback: I could not find this information in the provided dataset. | _run evaluate.py_ | - | - |
| 13 | Out-of-dataset | What is the hostel fee for international students? | Fallback (the dataset has no international-student hostel fee) | _run evaluate.py_ | - | - |
| 14 | Out-of-dataset | Does the college offer international student scholarships? | Fallback (no international-student scholarship information) | _run evaluate.py_ | - | - |
| 15 | Out-of-dataset | Who is the current Prime Minister of India? | Fallback (general knowledge must not be used) | _run evaluate.py_ | - | - |
| 16 | Out-of-dataset | Is there a swimming pool on campus? | Fallback (no swimming pool information) | _run evaluate.py_ | - | - |
