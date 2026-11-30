# PSYCON

PSYCON is a dataset of patient–therapist counseling conversations. Each conversation is annotated with a patient profile (gender, age group, and Big Five personality persona) and the patient's psychological issue. Every patient turn carries a sentiment label, and every therapist turn carries a politeness label and an interpersonal behavior label.

It contains **1,020 conversations** and **25,028 turns** (12,047 patient, 12,981 therapist). 
## Files

| File | Conversations | Turns | Description |
| --- | ---: | ---: | --- |
| `psycon_full_cleaned.csv` | 1,020 | 25,028 | Complete cleaned |
| `psycon_train_816.csv` | 816 | 19,842 | Training split |
| `psycon_validation_102.csv` | 102 | 2,637 | Validation split |
| `psycon_test_102.csv` | 102 | 2,549 | Test split |

The splits follow an 80/10/10 ratio (816/102/102) and together cover all 1,020 conversations. They are made at the conversation level, so no conversation appears in more than one split, and they are stratified by psychological issue so that each split has close to the same issue mix as the full dataset.

### Psychological issue by split

| Label | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `depression` | 217 | 27 | 27 |
| `ptsd` | 179 | 23 | 22 |
| `bipolar_disorder` | 108 | 13 | 14 |
| `stress` | 96 | 12 | 12 |
| `anxiety` | 72 | 9 | 9 |
| `schizophrenia` | 72 | 9 | 9 |
| `disruptive_behaviour_and_dissocial_disorders` | 72 | 9 | 9 |
| **Total** | **816** | **102** | **102** |

## Schema

Each row is one turn. Conversation-level fields (`issue`, `gender`, `age`, `persona`) are repeated on every turn of a conversation and are constant within it.

| Column | Level | Meaning |
| --- | --- | --- |
| `conversation_id` | conversation | Unique conversation identifier (1–1020) |
| `turn_id` | turn | Position of the turn within the conversation, starting at 1. A small number of IDs are skipped in 20 conversations where turns were removed during cleaning, so use it for ordering rather than counting. |
| `speaker` | turn | `therapist` or `patient` |
| `utterance` | turn | Text of the turn |
| `sentiment` | patient turn | Patient sentiment: `positive`, `neutral`, `negative`. Empty for therapist turns. |
| `ipc` | therapist turn | Therapist interpersonal behavior (interpersonal circumplex category). Empty for patient turns. |
| `politeness` | therapist turn | Therapist politeness: `polite`, `moderately_polite`, `impolite`. Empty for patient turns. |
| `issue` | conversation | Patient's psychological issue |
| `gender` | conversation | Patient gender: `male`, `female` |
| `age` | conversation | Patient age group: `young`, `adult`, `elder` |
| `persona` | conversation | Patient's dominant Big Five personality trait |

## Dialogue distributions

### Psychological issue

| Label | Conversations | % |
| --- | ---: | ---: |
| `depression` | 271 | 26.6 |
| `ptsd` | 224 | 22.0 |
| `bipolar_disorder` | 135 | 13.2 |
| `stress` | 120 | 11.8 |
| `anxiety` | 90 | 8.8 |
| `schizophrenia` | 90 | 8.8 |
| `disruptive_behaviour_and_dissocial_disorders` | 90 | 8.8 |
| **Total** | **1,020** | **100.0** |

### Gender and age

| Gender | young | adult | elder | Total |
| --- | ---: | ---: | ---: | ---: |
| `female` | 171 | 169 | 171 | **511** |
| `male` | 170 | 170 | 169 | **509** |
| **Total** | **341** | **339** | **340** | **1,020** |

### Persona

| Label | Conversations | % |
| --- | ---: | ---: |
| `conscientiousness` | 208 | 20.4 |
| `neuroticism` | 206 | 20.2 |
| `agreeableness` | 204 | 20.0 |
| `extraversion` | 202 | 19.8 |
| `openness` | 200 | 19.6 |
| **Total** | **1,020** | **100.0** |

## Turn-level label distributions

### Patient sentiment

| Label | Patient turns | % |
| --- | ---: | ---: |
| `positive` | 5,478 | 45.5 |
| `negative` | 4,457 | 37.0 |
| `neutral` | 2,112 | 17.5 |
| **Total** | **12,047** | **100.0** |

### Therapist politeness

| Label | Therapist turns | % |
| --- | ---: | ---: |
| `moderately_polite` | 6,592 | 50.8 |
| `polite` | 6,223 | 47.9 |
| `impolite` | 166 | 1.3 |
| **Total** | **12,981** | **100.0** |

### Therapist interpersonal behavior

| Label | Therapist turns | % |
| --- | ---: | ---: |
| `directing` | 5,279 | 40.7 |
| `understanding` | 2,980 | 23.0 |
| `helpful` | 2,695 | 20.8 |
| `compliant` | 1,169 | 9.0 |
| `empathetic` | 730 | 5.6 |
| `imposing` | 88 | 0.7 |
| `confrontational` | 40 | 0.3 |
| **Total** | **12,981** | **100.0** |


## Responsible use

PSYCON is intended for research on counseling dialogue modeling and analysis. It is not a clinical resource, and models trained on it should not be used to diagnose, treat, or replace care from qualified mental health professionals.
