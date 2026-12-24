# Data provenance check (2026-12-12)

The local files came from Hugging Face mirrors. They were compared with the owners' files in the
UNSW SharePoint folders linked from the dataset pages
(research.unsw.edu.au/projects/unsw-nb15-dataset and .../toniot-datasets) by size and SHA-256.

| Local file | Owner's file | Bytes | SHA-256 | Result |
|---|---|---|---|---|
| unsw_nb15/test.csv | CSV Files/Training and Testing Sets/UNSW_NB15_training-set.csv | 32,293,018 | bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa | identical |
| unsw_nb15/train.csv | CSV Files/Training and Testing Sets/UNSW_NB15_testing-set.csv | 15,380,800 | 734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559 | identical |
| ton_iot/train_test_network.csv | Train_Test_datasets/Train_Test_Network_dataset/train_test_network.csv | 29,902,775 | 26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974 | identical |

The mirror swapped the names "train" and "test" of UNSW-NB15 (the 175,341-row file is the owner's
training set). The study concatenates both files before sampling, so nothing changes.

Consequence: the UNSW-NB15 and TON_IoT results were already computed on the owners' files; no rerun is needed.

CICIoT2023 is NOT verified. The owner's download (cicresearch.ca/IOTDataset/CIC_IOT_Dataset2023/)
is behind a form asking for name, e-mail, organisation, job title and country, which the author must
fill in personally. The local file remains a third-party subsample (lacg030175/CIC-IoT-2023).
