This is where the dataset would go if running the Jupyter notebooks in-place. Dataset from PGIMER is confidential and was obtained for research purposes only thus NOT published here.

See below for `df.info()` output to get a sense of the data. NB pancreatitis is the target feature.

```
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 603 entries, 0 to 602
Data columns (total 52 columns):
 #   Column                      Non-Null Count  Dtype   
---  ------                      --------------  -----   
 0   abdominal_pain              600 non-null    category
 1   acid_peptic_disease         602 non-null    category
 2   anaemia                     540 non-null    category
 3   anorexia                    601 non-null    category
 4   bedridden                   597 non-null    category
 5   bone_disease                569 non-null    category
 6   bone_pain                   600 non-null    category
 7   cholecystectomy             600 non-null    category
 8   constipation                602 non-null    category
 9   dental_abnormalities        594 non-null    category
 10  depression                  602 non-null    category
 11  diabetes_mellitus           592 non-null    category
 12  dysuria                     602 non-null    category
 13  emotional_lability          603 non-null    category
 14  epulis                      595 non-null    category
 15  fracture                    599 non-null    category
 16  gallstone_disease           602 non-null    category
 17  goitre                      591 non-null    category
 18  graveluria                  602 non-null    category
 19  haematuria                  601 non-null    category
 20  hydronephrosis              589 non-null    category
 21  hypertension                575 non-null    category
 22  irritability                602 non-null    category
 23  kidney_disease              574 non-null    category
 24  lymph_node                  595 non-null    category
 25  memory_loss                 602 non-null    category
 26  nausea_vomit                601 non-null    category
 27  nephrocalcinosis            571 non-null    category
 28  nephrolithiasis             572 non-null    category
 29  ofc                         535 non-null    category
 30  palp_nodules                599 non-null    category
 31  polyuria                    602 non-null    category
 32  proximal_myopathy           591 non-null    category
 33  psychiatric_abnormalities   601 non-null    category
 34  renal_colic                 582 non-null    category
 35  sex                         603 non-null    category
 36  weakness_fatigue            602 non-null    category
 37  weight_loss                 602 non-null    category
 38  25oh_vitamin_d              503 non-null    float64 
 39  age                         602 non-null    float64 
 40  blood_urea_nitrogen         510 non-null    float64 
 41  bmi                         457 non-null    float64 
 42  glomerular_filtration_rate  495 non-null    float64 
 43  haemoglobin                 540 non-null    float64 
 44  plasma_pth                  591 non-null    float64 
 45  serum_alp                   566 non-null    float64 
 46  serum_calcium               592 non-null    float64 
 47  serum_creatinine            568 non-null    float64 
 48  serum_phosphorus            579 non-null    float64 
 49  systolic_bp                 555 non-null    float64 
 50  total_leukocyte_count       497 non-null    float64 
 51  pancreatitis                603 non-null    category
dtypes: category(39), float64(13)
memory usage: 84.5 KB
```