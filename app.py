{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 5,
   "id": "663c97c7-0419-4c68-8fde-f8d91f6cd343",
   "metadata": {},
   "outputs": [],
   "source": [
    "import streamlit as st\n",
    "import pandas as pd\n",
    "import joblib\n",
    "\n",
    "# ================================\n",
    "# Load Model and Scaler\n",
    "# ================================\n",
    "model = joblib.load(\"late_delivery_risk_model.pkl\")\n",
    "scaler = joblib.load(\"scaler.pkl\")\n",
    "\n",
    "# ================================\n",
    "# Streamlit UI\n",
    "# ================================\n",
    "st.set_page_config(page_title=\"Late Delivery Risk Predictor\", layout=\"wide\")\n",
    "st.title(\"🚚 Late Delivery Risk Prediction\")\n",
    "st.markdown(\"Upload order details to predict whether an order is **High Risk (Late)** or **Low Risk (On Time)**.\")\n",
    "\n",
    "# File Uploader\n",
    "uploaded_file = st.file_uploader(\"Upload a CSV file\", type=[\"csv\"])\n",
    "\n",
    "if uploaded_file:\n",
    "    # Load CSV\n",
    "    new_data = pd.read_csv(uploaded_file)\n",
    "    st.subheader(\"Preview of Uploaded Data\")\n",
    "    st.dataframe(new_data.head())\n",
    "\n",
    "    # Drop target column if present\n",
    "    if \"late_delivery_risk\" in new_data.columns:\n",
    "        new_data = new_data.drop(\"late_delivery_risk\", axis=1)\n",
    "\n",
    "    # Encode categoricals (basic encoding – replace with your pipeline if needed)\n",
    "    for col in new_data.select_dtypes(include=['object']).columns:\n",
    "        new_data[col] = new_data[col].astype(\"category\").cat.codes\n",
    "\n",
    "    # Scale numeric features\n",
    "    new_data_scaled = pd.DataFrame(scaler.transform(new_data), columns=new_data.columns)\n",
    "\n",
    "    # Predict\n",
    "    preds = model.predict(new_data_scaled)\n",
    "    new_data[\"Predicted Risk\"] = preds\n",
    "    new_data[\"Predicted Risk\"] = new_data[\"Predicted Risk\"].map({0: \"Low Risk\", 1: \"High Risk\"})\n",
    "\n",
    "    # Highlight High Risk in red\n",
    "    def highlight_risk(val):\n",
    "        color = 'red' if val == \"High Risk\" else 'green'\n",
    "        return f'color: {color}; font-weight: bold'\n",
    "\n",
    "    st.subheader(\"Prediction Results\")\n",
    "    st.dataframe(new_data.style.applymap(highlight_risk, subset=[\"Predicted Risk\"]))\n",
    "\n",
    "    # Summary Chart\n",
    "    st.subheader(\"Summary\")\n",
    "    summary = new_data[\"Predicted Risk\"].value_counts()\n",
    "    st.bar_chart(summary)\n",
    "else:\n",
    "    st.info(\"Please upload a CSV file to begin.\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "id": "8f474b2a-9ff4-49f3-b9cc-51233e995048",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:base] *",
   "language": "python",
   "name": "conda-base-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.7"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
