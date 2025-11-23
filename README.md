# ChainGuard - DeFi Transaction Fraud Detection

A production-ready Streamlit application for detecting fraudulent cryptocurrency transactions using machine learning.

## Features

- **Single Transaction Analysis**: Real-time fraud classification with confidence scores
- **Risk Scoring**: 0-100 risk scale with color-coded alerts
- **Security Alerts**: Actionable recommendations based on risk level
- **Risk Dashboard**: Visualize transaction risk distribution and fraud patterns
- **Batch Processing**: Upload CSV files for bulk predictions
- **Wallet Obfuscation**: Optional SHA-256 hashing of wallet addresses for privacy
- **Modern UI**: Clean, intuitive interface with styled cards and visualizations

## Setup Instructions

### 1. Install Dependencies

\`\`\`bash
pip install -r requirements.txt
\`\`\`

### 2. Add Model Files

Place your trained model files in the app directory:
- `model.pkl` - The trained Random Forest classifier
- `scaler.pkl` (optional) - StandardScaler for feature normalization
- `encoder.pkl` (optional) - LabelEncoder for categorical features

### 3. Generate Sample Data (Optional)

\`\`\`bash
python generate_sample_data.py
\`\`\`

This creates `test_sample.csv` with 500 sample transactions for testing the batch upload feature.

### 4. Run the App

\`\`\`bash
streamlit run app.py
\`\`\`

The app will open in your default browser at `http://localhost:8501`

## How to Use

### Single Transaction Analysis

1. Navigate to the "Predict Transaction" tab
2. Enter transaction details in the expander form
3. Click "Analyze Transaction"
4. View results including:
   - Prediction class (Normal/Fraudulent)
   - Confidence score
   - Risk score (0-100)
   - Security alert with recommendations

### Risk Dashboard

1. Go to the "Risk Dashboard" tab
2. View top 10 riskiest transactions
3. Explore visualizations:
   - Risk score distribution histogram
   - Fraud vs Normal classification pie chart
4. Review summary statistics

### Batch Processing

1. In the sidebar, upload a CSV file containing transactions
2. The CSV must include these columns:
   - transaction_value
   - gas_price
   - gas_used
   - input_data_size
   - sender_history_score
   - receiver_history_score
   - num_contract_calls
   - is_smart_contract

3. Results are displayed automatically
4. Download predictions as CSV

## Feature Descriptions

| Feature | Description |
|---------|-------------|
| transaction_value | Amount of cryptocurrency transferred (ETH) |
| gas_price | Gas price in Gwei |
| gas_used | Total gas consumed by transaction |
| input_data_size | Size of transaction input data in bytes |
| sender_history_score | Trust score based on sender's historical behavior (0-100) |
| receiver_history_score | Trust score based on receiver's historical behavior (0-100) |
| num_contract_calls | Number of smart contracts called |
| is_smart_contract | Binary flag: 1 if contract interaction, 0 otherwise |

## Security Features

- **Wallet Address Obfuscation**: Optional SHA-256 hashing to protect wallet privacy
- **Risk Categorization**: Three-tier alert system (Low/Medium/High)
- **Confidence Thresholds**: Clear confidence scores for all predictions

## Risk Score Interpretation

- **0-50**: Low Risk (✅ Normal Transaction)
- **50-80**: Medium Risk (⚠️ Add to Watchlist)
- **80-100**: High Risk (🚨 Flag for Investigation)

## Troubleshooting

### Model not found error
- Ensure `model.pkl` is in the app directory
- Check file permissions

### Missing columns error in batch upload
- Verify CSV contains all required feature columns
- Column names must match exactly (case-sensitive)

### Slow predictions
- Model performance depends on data size
- For large batches, process in chunks

## Model Information

- **Model Type**: Random Forest Classifier
- **Input Features**: 8-12 blockchain transaction features
- **Output**: Binary classification (Normal/Fraudulent) with probability scores
- **Training Data**: Labeled blockchain transaction dataset

## License

MIT License - See LICENSE file for details
