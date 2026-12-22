# Kenya Judicial Bail Equity Scorecard

Equality before the law shouldn't depend on what you can deposit at the court registry. This project is my attempt to test whether, in Kenya, it does.

**Research question:** Among people charged with comparable offences, does ability to pay predict time spent in pretrial detention?

**Status:** pilot instrument. No court data has been collected or assessed yet.

## Why it matters

The Constitution guarantees equality (Article 27), release on reasonable conditions unless there are compelling reasons (Article 49(1)(h)) and justice irrespective of status (Article 159(2)(a)). Article 49(2) bars remand for offences punishable by a fine only or by not more than six months.

As of 28 July 2026, 25,506 of the 63,465 people in custody, about 40%, were unconvicted ([UNODC](https://www.unodc.org/roea/en/stories/when-the-prison-gate-opens-both-ways.html)). The figure does not show how many are held because they cannot pay. That is the gap this tool is built to examine.

## What it measures

A 100-point scorecard: Social 60, Governance 40.

| Indicator | Weight |
| --- | --- |
| S1 Affordability of cash bail | 15 |
| S2 Non-monetary release | 15 |
| S3 Money-linked detention | 20 |
| S4 Representation gap | 10 |
| G1 Bail information reports | 15 |
| G2 Consistency of cash bail | 10 |
| G3 Written reasons for denial | 10 |
| G4 Public data | 5 |

An indicator needs at least 10 eligible cases. No grade is given if less than 70 points can be measured. A confirmed Article 49(2) breach caps the grade at C.

The weights and scoring bands are my own proposals, not legal standards.

## Run it

Requires Python 3.12 or later with the pinned requirements.

```bash
pip install -r requirements.txt
streamlit run app.py
```

In the sidebar, download the CSV template, fill one row per accused person for one court station, and upload it. To explore without data, tick **Show synthetic demo data**. The demo values are random and describe no court or person.

## Data protection

Do not commit case files or upload names, case numbers or other identifying details. Use anonymous study codes. Fieldwork needs Judiciary permission, a NACOSTI research licence and compliance with the Data Protection Act, 2019. Check where the app is hosted before uploading real data.

## Limitations

One station cannot speak for the Judiciary. A difference between groups shows association, not cause.

## Author

Gikonyo Ndugu, Independent Researcher/Consultant, Nairobi. ORCID [0009-0000-4524-5384](https://orcid.org/0009-0000-4524-5384).
