# TapFix: Low-Effort Repair of Machine-Generated Fields on Mobile

TapFix is a research prototype for CSE 518 (Foundations of HCI, Stony Brook University, Fall 2026). It tests one idea: **when an AI fills in structured fields, correcting a wrong value should cost about as much as accepting a right one.** The repo contains the study app used in a within-subjects comparison of three review interfaces, and the analysis script, which includes a Keystroke-Level Model (KLM).

**Live app:** https://piyushsharma149.github.io/tapfix-study/ (works on Chrome for Android and Safari for iPhone. Voice needs https and microphone permission.)

## The three conditions

| Code | Name | Confirm | Repair a wrong value |
|---|---|---|---|
| B | Baseline (standard form) | Submit button | Small dropdowns for Category and Action. Retype the Product on the on-screen keyboard. |
| L | Large-touch | One "Confirm all" tap | Tap the field, then tap one of the large option chips. |
| T | TapFix | One "Confirm all" tap | Tap the field and **say** the value, or tap a chip. If the recognizer mishears, fixing it takes one more chip tap. |

B vs L isolates the effect of large targets plus chip repair. L vs T isolates the effect of voice.

## Repository structure

```
index.html            The whole study app: HTML, CSS and JavaScript in one file. No build step, no server.
analysis/analysis.py  Statistics and the KLM: reads the exported CSV/JSON and prints the results.
README.md             This file.
```

### Inside index.html (top to bottom)

| Section | What it does |
|---|---|
| `<style>` | Layout for the phone. `.bl-*` styles the Baseline form; `.card`, `.chip` and `.mic` style the large-target conditions. |
| Constants (`FIELDS`, `OPTIONS`) | The three fields and their closed vocabularies: Category (5 values), Product (6), Requested action (5). |
| Near-miss maps (`PRODUCT_PAIR`, `CAT_MISS`, `actionMiss`) | How a planted error is generated. Errors are plausible near misses, such as Refund in place of Replacement or Earbuds in place of Headphones. |
| `SCENARIOS`, `PRACTICE` | 30 customer-support scenarios, each written 3 ways, plus 4 practice records. Each message states or clearly implies the correct values. |
| `buildSets()` | Builds 3 matched record sets (A, B, C) of 30 records each. Scenarios 1 to 18 carry one planted error, giving 18 wrong fields out of 90 (20%). Which field is wrong rotates across sets. |
| `ORDERS`, `planFor(pid)` | Counterbalancing. Participant p gets condition order (p-1) mod 6, covering all 6 orders. Sets rotate so that across 12 participants every condition meets every set 4 times and appears in every position 4 times. |
| `rng`, `shuffle` | Seeded shuffle, so each participant's record order is random but can be reproduced. |
| Session state (`S`, `save`, `logEv`) | Session state is saved to localStorage after every screen, so a reload resumes the session. `logEv` records a timestamped event for every tap, dropdown open and voice result. |
| Speech (`SR`, `SYN`, `rankOptions`) | Web Speech API. The recognizer's top 5 transcripts are matched against the field's closed vocabulary using synonyms and edit distance. The best match is applied and the next two are highlighted. |
| `screenWelcome` | Participant-facing start for self-run links (`?p=N`): consent, three demographic questions, mic check. |
| `screenHome`, `route` | Researcher setup screen (participant number, session length, confirmation mode, mic test, data export) and the flow: instructions, then practice, trials and an ease rating for each condition. |
| `runTrial` | Renders one record in the right condition, handles the interaction, and writes one trial row. |
| `screenDone`, `shareSession`, `exportSessions` | End screen. Self-run: sends one results file (JSON content, named `.txt` because Chrome on Android cannot share `.json`) through the phone's share sheet (download as fallback). Researcher-run: shows a summary and downloads the full JSON with events first, then the trials CSV and the ratings CSV. |

## Running a session

There are two ways to run a participant.

**Self-run on the participant's own phone (used in this study).** Send participant N the link `https://piyushsharma149.github.io/tapfix-study/?p=N`. The link fixes the participant number and the Confirm-all mode, and runs the short session (15 screens per condition, 9 planted errors, about 15 minutes). Add `&len=full` for 30 screens per condition. The participant sees a consent and demographics screen (age range, how often they use voice input, whether English is their first language) and a microphone check, then the three conditions in their counterbalanced order. At the end, **Send my results** opens the phone's share sheet with one results file (`tapfix_full_P<N>_*.txt`, JSON inside), which they send back by message or email. If they leave and reopen the link, the session resumes.

**Researcher-run on one phone.** Open the link without `?p=`. Enter the participant number (1 to 12; use 90 and up for pilots, which the analysis drops) and hand over the phone. At the end, tap **Download this participant's data**. The start screen can also export all sessions stored on the phone.

Each condition has 4 practice screens, then 30 screens (15 in a short session), then a 1 to 7 ease rating.

## Data format

`tapfix_trials_*.csv` has one row per screen, with these columns:
* `pid`, `cond`, `set`, `block`, `practice`, `rec`, `scenario`, `mode`, `len`
* `ms`: time from the record appearing to the Submit or Confirm-all tap
* `hidden_ms`: how long the page was hidden during that screen (the participant switched apps). The analysis drops these screens from time measures only.
* `<field>_sugg`, `<field>_truth`, `<field>_final`, `<field>_ok`, `<field>_method` (accept, dropdown, keyboard, chip, voice or voice+chip), `<field>_voice_n`, `<field>_voice_wrong`, `<field>_voice_heard`
* `has_error`, `wrong_accepted` (a planted error left in place), `caught` (a planted error corrected), `introduced` (a correct value changed to a wrong one), `all_correct`

`tapfix_full_*.json` holds the full sessions: trials, ratings, demographics, device user agent, and the event log, which has the voice latency for each recognition. Self-run participants send only this file, as `tapfix_full_*.txt` with the same JSON content when it goes through the share sheet; `analysis.py` rebuilds the trial and rating tables from it. If a participant ran the study twice, only their first finished session is kept.

## Analysis

```
pip install pandas scipy statsmodels
python analysis/analysis.py data/
```

Put every file participants sent back into `data/`.

For each participant and condition, the script computes:
* time per record
* wrong-acceptance rate
* correction accuracy (catch rate)
* errors introduced

It then runs a one-way repeated-measures ANOVA, followed by paired t-tests with Holm correction, with Friedman and Wilcoxon tests as non-parametric checks. Ease ratings are tested with Friedman.

Last, it compares the KLM's predicted time against the observed time for each record type. The KLM uses the operator values from the course (M = 1.2 s, P = 1.1 s, B = 0.1 s, K = 0.2 s) plus a speech operator measured from the logs.

## Limitations of the prototype

* The suggestions are pre-computed with planted errors. There is no live model.
* Speech uses the browser's recognizer, so its latency depends on the network.
* The Baseline Product field is free text, so a typo counts as a wrong final value.
* Self-run sessions are unsupervised and run on different phones. Device is constant within each participant, so the within-subjects comparison holds, but absolute times vary between people.
