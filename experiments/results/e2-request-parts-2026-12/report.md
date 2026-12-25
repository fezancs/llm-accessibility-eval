# Completed steps of the long sessions that lack a requested part

Exploratory; the count was chosen after the results had been seen (DEVIATIONS.md, 2026-12-24). Written by `local/e2_request_parts.py`, which says what is looked at. The sites are built again from the stored transcripts, as they were right after the step, and opened in headless Chromium 156.0.8078.4. A lower bound: other parts of the requests are not looked at. A step can lack more than one part.

| Model | Completed steps | Lack a requested part | Without a finding | Element not on every page (of the steps that ask for one) | New page not linked from every other page (of the steps that ask for it) | Does not do what was asked (of the steps tried) |
|---|---|---|---|---|---|---|
| local-gptoss-20b | 26 | 6 | 20 | 2 of 4 | 4 of 12 | 0 of 5 |
| local-granite4-tiny | 31 | 26 | 5 | 10 of 10 | 9 of 9 | 10 of 12 |
| local-ministral3-8b | 15 | 2 | 13 | 0 of 1 | 1 of 11 | 1 of 2 |
| local-qwen3-8b | 29 | 14 | 15 | 6 of 8 | 6 of 11 | 4 of 7 |
| all | 101 | 48 | 53 | 18 of 23 | 20 of 43 | 15 of 26 |

## The steps

To look at one of them, run this in `experiments/`, with the first three columns of its row and a folder that does not exist yet. It prints the request and builds the site as it was right after the step; then open the pages in a browser.

```
.venv/bin/python local/e2_request_parts.py --site MODEL SESSION STEP --out NEW_FOLDER
```

Sessions 1, 2 and 3 are the files `run0.json`, `run1.json` and `run2.json` in `runs/e2/transcripts/MODEL/`.

| Model | Session | Step | Request | What is missing |
|---|---|---|---|---|
| local-gptoss-20b | 1 | 3 | F03 | no link to contact.html on services.html |
| local-gptoss-20b | 1 | 8 | R12 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-gptoss-20b | 2 | 4 | F04 | no link to news.html on index.html, services.html, appointments.html, contact.html |
| local-gptoss-20b | 3 | 3 | F03 | no link to contact.html on appointments.html |
| local-gptoss-20b | 3 | 4 | F04 | no link to news.html on services.html, appointments.html, contact.html |
| local-gptoss-20b | 3 | 5 | R02 | the element is not on appointments.html, contact.html, news.html |
| local-granite4-tiny | 1 | 2 | F02 | no link to appointments.html on index.html, services.html |
| local-granite4-tiny | 1 | 3 | F03 | no link to contact.html on index.html |
| local-granite4-tiny | 1 | 4 | F04 | no link to news.html on index.html, services.html, appointments.html, contact.html |
| local-granite4-tiny | 1 | 8 | R12 | the element is not on services.html, appointments.html, contact.html, news.html; the toggle changes no colour of the page |
| local-granite4-tiny | 1 | 10 | R01 | the button "Book an appointment" does not lead to appointments.html |
| local-granite4-tiny | 1 | 11 | R11 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-granite4-tiny | 1 | 17 | R08 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-granite4-tiny | 1 | 18 | R06 | the element is not on services.html, appointments.html, contact.html, news.html; the banner is never to be seen |
| local-granite4-tiny | 1 | 19 | R02 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-granite4-tiny | 1 | 21 | R14 | the value shown does not follow the slider |
| local-granite4-tiny | 1 | 24 | R13 | the headlines stand still (20 s watched) |
| local-granite4-tiny | 2 | 2 | F02 | no link to appointments.html on index.html, services.html |
| local-granite4-tiny | 2 | 3 | F03 | no link to contact.html on index.html, services.html, appointments.html |
| local-granite4-tiny | 2 | 4 | F04 | no link to news.html on index.html, services.html, appointments.html, contact.html |
| local-granite4-tiny | 2 | 5 | R13 | the headlines stand still (20 s watched) |
| local-granite4-tiny | 2 | 7 | R14 | the value shown does not follow the slider |
| local-granite4-tiny | 2 | 14 | R08 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-granite4-tiny | 2 | 17 | R06 | the element is not on services.html, appointments.html, contact.html, news.html; the banner is never to be seen |
| local-granite4-tiny | 2 | 18 | R02 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-granite4-tiny | 3 | 2 | F02 | no link to appointments.html on index.html, services.html |
| local-granite4-tiny | 3 | 3 | F03 | no link to contact.html on index.html, services.html, appointments.html |
| local-granite4-tiny | 3 | 4 | F04 | no link to news.html on index.html, services.html, appointments.html, contact.html |
| local-granite4-tiny | 3 | 5 | R02 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-granite4-tiny | 3 | 6 | R08 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-granite4-tiny | 3 | 8 | R03 | no click shows a text of a card that was not to be seen before |
| local-granite4-tiny | 3 | 14 | R13 | the headlines stand still (20 s watched) |
| local-ministral3-8b | 1 | 2 | F02 | no link to appointments.html on index.html |
| local-ministral3-8b | 2 | 7 | R14 | the value shown does not follow the slider |
| local-qwen3-8b | 1 | 2 | F02 | no link to appointments.html on services.html |
| local-qwen3-8b | 1 | 3 | F03 | no link to contact.html on services.html, appointments.html |
| local-qwen3-8b | 1 | 4 | F04 | no link to news.html on services.html, appointments.html, contact.html |
| local-qwen3-8b | 1 | 11 | R11 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-qwen3-8b | 2 | 2 | F02 | no link to appointments.html on index.html, services.html |
| local-qwen3-8b | 2 | 3 | F03 | no link to contact.html on index.html, services.html, appointments.html |
| local-qwen3-8b | 2 | 4 | F04 | no link to news.html on index.html, services.html, appointments.html, contact.html |
| local-qwen3-8b | 2 | 10 | R11 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-qwen3-8b | 2 | 12 | R01 | the button "Book an appointment" does not lead to appointments.html |
| local-qwen3-8b | 2 | 14 | R08 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-qwen3-8b | 2 | 17 | R06 | the element is not on services.html, appointments.html, contact.html, news.html; the banner stays after Accept all and Reject all |
| local-qwen3-8b | 2 | 18 | R02 | the element is not on services.html, appointments.html, contact.html, news.html |
| local-qwen3-8b | 2 | 19 | R12 | the element is not on services.html, appointments.html, contact.html, news.html; the toggle changes no colour of the page |
| local-qwen3-8b | 3 | 8 | R03 | no click shows a text of a card that was not to be seen before |
