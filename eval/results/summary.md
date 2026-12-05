# Routing accuracy (151 complaints)

LLM: `ollama:llama3.1:8b`

| system | top-1 | top-3 | top-5 | division | hazard top-1 | non-English top-1 | time (s) |
|---|---|---|---|---|---|---|---|
| keyword_baseline | 55.0% | 76.8% | 81.5% | 76.8% | 60.0% (n=20) | 7.7% (n=13) | 0.0 |
| retrieval_only | 69.5% | 87.4% | 90.7% | 87.4% | 75.0% (n=20) | 7.7% (n=13) | 3.6 |
| rag_agent | 80.1% | 90.7% | 90.7% | 91.4% | 75.0% (n=20) | 15.4% (n=13) | 1942.3 |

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
| Residential Bin Lid Damaged | Injured - Wildlife | 1 |
| Property Standards and Maintenance Violations | Damaged Concrete Sidewalk | 1 |
| Pick up Dead Wildlife | Construction Noise | 1 |
| Injured - Wildlife | Pick up Dead Wildlife | 1 |
| General Pruning | Tree Emergency Clean-Up | 1 |
| Road Pothole / Road Damage | Zoning Regulations Violations | 1 |
| Sidewalk Snow Clearing Required | Waste Set Out - Wrong Location / Time/ Day | 1 |
| Res / Garbage / Not Picked Up | Icy Sidewalk Needs Salting | 1 |
| Res / Recycle / Not Picked Up | Curb Day Collection - Complaint - Solid Waste Management | 1 |
| Clean up Illegal Dumping on City Road Allowance | Residential Furniture / Not Picked Up | 1 |

## Most common mistakes: rag_agent

| true type | predicted | count |
|---|---|---|
| Water Service Line-Leaking | Watermain-Possible Break | 2 |
| Residential Bin Lid Damaged | Res / Garbage / Not Picked Up | 1 |
| Property Standards and Maintenance Violations | Sewer Service Line-Blocked | 1 |
| Pick up Dead Wildlife | Report an Encroachment on City Property | 1 |
| Injured - Wildlife | Pick up Dead Wildlife | 1 |
| Road Pothole / Road Damage | Street Furniture Request | 1 |
| Road Pothole / Road Damage | Clean up Debris on Road | 1 |
| Sidewalk Snow Clearing Required | Road Salting Request | 1 |
| Res / Garbage / Not Picked Up | Clean up Litter on Sidewalks and Boulevards | 1 |
| Sewer Service Line-Blocked | Clean up Illegal Dumping on City Road Allowance | 1 |

Confidence check (threshold 0.6): confident n=151 top-1=80.1%, unsure n=0 top-1=0.0%
