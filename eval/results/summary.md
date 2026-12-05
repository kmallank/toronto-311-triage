# Routing accuracy (151 complaints)

Embedding model: `intfloat/multilingual-e5-small`

LLM: `ollama:llama3.1:8b`

| system | top-1 | top-3 | top-5 | division | English top-1 | hazard top-1 | non-English top-1 | non-English top-5 | time (s) |
|---|---|---|---|---|---|---|---|---|---|
| keyword_baseline | 55.0% | 76.8% | 81.5% | 76.8% | 59.4% | 60.0% (n=20) | 7.7% (n=13) | 15.4% | 0.0 |
| retrieval_only | 71.5% | 92.1% | 96.0% | 90.7% | 73.9% | 70.0% (n=20) | 46.2% (n=13) | 84.6% | 7.8 |
| rag_agent | 82.8% | 95.4% | 96.0% | 94.7% | 83.3% | 95.0% (n=20) | 76.9% (n=13) | 84.6% | 2237.4 |

## Most common mistakes: keyword_baseline

| true type | predicted | count |
|---|---|---|
| Road Plowing Request | Sidewalk Snow Clearing Required | 2 |
| Residential Bin Wheel Damaged | Residential Bin Body or Handle Damaged | 2 |
| Property Standards and Maintenance Violations | Multi-residential Front End Loaded Oversized Items Not Picked Up | 1 |
| Pick up Dead Wildlife | Residential Bin Lid Damaged | 1 |
| Injured - Wildlife | Road - Sinking | 1 |
| Injured - Wildlife | Pick up Dead Wildlife | 1 |
| Injured - Wildlife | Residential Bin Lid Damaged | 1 |
| General Pruning | Clean up Illegal Dumping on City Road Allowance | 1 |
| Road Pothole / Road Damage | Clean up Debris on Road | 1 |
| Road Pothole / Road Damage | Residential Bin Lid Damaged | 1 |

## Most common mistakes: retrieval_only

| true type | predicted | count |
|---|---|---|
| General Pruning | Tree Emergency Clean-Up | 2 |
| Residential or Park Tree Removal | Tree Emergency Clean-Up | 2 |
| Property Standards and Maintenance Violations | Residential Bin Wheel Damaged | 1 |
| Pick up Dead Wildlife | Injured - Wildlife | 1 |
| Road Pothole / Road Damage | Driveway Blocked By Plowed Snowbank | 1 |
| Road Pothole / Road Damage | Clean up Debris on Road | 1 |
| Sidewalk Snow Clearing Required | Unreasonable and Persistent Noise | 1 |
| Amplified Sound or Instrument Sound | Construction Noise | 1 |
| Res / Organic Green Bin / Not Picked Up | Res / Garbage / Not Picked Up | 1 |
| Clean up Illegal Dumping on City Road Allowance | Multi-residential Front End Loaded Oversized Items Not Picked Up | 1 |

## Most common mistakes: rag_agent

| true type | predicted | count |
|---|---|---|
| Water Service Line-Leaking | Watermain-Possible Break | 3 |
| Waste or Illegal Dumping on Private Property | Clean up Illegal Dumping on City Road Allowance | 2 |
| Animal Noise | Unreasonable and Persistent Noise | 2 |
| Injured - Wildlife | Pick up Dead Wildlife | 1 |
| Sidewalk Snow Clearing Required | Pick up Dead Wildlife | 1 |
| Zoning Regulations Violations | Report an Encroachment on City Property | 1 |
| Long Grass and Prohibited Plants on Private Property | Res / Garbage / Not Picked Up | 1 |
| Residential: Recycle Bin: Missing | Res / Recycle / Not Picked Up | 1 |
| Residential: Garbage Bin: Missing | Res / Garbage / Not Picked Up | 1 |
| Curb Day Collection - Complaint - Solid Waste Management | Res / Recycle / Not Picked Up | 1 |

### Confidence check: rag_agent

| confidence | n | top-1 |
|---|---|---|
| 0.9 | 94 | 97.9% |
| 0.7 | 32 | 71.9% |
| 0.4 | 25 | 40.0% |

Clarifying questions asked (confidence < 0.6): 25 of 151. They cover 15 of the agent's 26 mistakes.
