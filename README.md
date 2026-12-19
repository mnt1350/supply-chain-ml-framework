# Integrated ML Framework for Supply Chain Decision-Making

This repository contains the implementation and sample data for an integrated machine learning framework supporting:
1. Demand forecasting
2. Inventory / order quantity optimization
3. Supplier evaluation

## Repository Structure
- data/M5_Sample_1000.csv — sample sales data
- data/raw/calendar.csv — M5 calendar reference file
- src/Defense_Demo.py — main framework implementation
- src/charts.py — chart generation script
- results/figures/ — output figures
- requirements.txt — required Python packages

## Full M5 Dataset
The full M5 dataset files (sales_train_evaluation.csv, sales_train_validation.csv, sell_prices.csv, sample_submission.csv) are not stored in this repository due to size limits. They are available from the official M5 competition on Kaggle:
https://www.kaggle.com/competitions/m5-forecasting-accuracy/data

## Note on Calendar
The sample sales data covers 2021–2023, while the reference calendar covers 2011–2014, so direct date merging is not performed in this version.

## Author
Mohammad Nabavi Tabatabaei — mnt.document@gmail.com
