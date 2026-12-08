# Data

`bank-additional-full.csv` is the UCI **Bank Marketing** dataset (the `bank-additional-full` version).

- Source: https://archive.ics.uci.edu/dataset/222/bank+marketing
- Size: 41,188 rows, 20 input columns + target `y`, semicolon separated, 5.8 MB
- License: Creative Commons Attribution 4.0 (CC BY 4.0), so redistribution with attribution is allowed
- Citation: S. Moro, P. Cortez and P. Rita. "A Data-Driven Approach to Predict the Success of Bank Telemarketing." Decision Support Systems, 2014.
- SHA-256: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`

`scripts/01_get_data.py` checks this hash and re-downloads the file from UCI if it is missing.
