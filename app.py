import streamlit as st, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
st.set_page_config(page_title="Pune Rent Prediction",page_icon="🏠")
st.title("🏠 Pune Rent Prediction"); st.write("Made by Manoj Chaudhary | Estimate fair monthly rent in Pune")
df=pd.read_csv("pune_rent.csv")
X,y=df.drop(columns=["Rent"]),df["Rent"]
pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),["Area","Furnishing"])],remainder="passthrough")
model=Pipeline([("pre",pre),("m",RandomForestRegressor(n_estimators=300,random_state=42))]).fit(X,y)
st.dataframe(df.head(20),use_container_width=True)
st.bar_chart(df.groupby("Area")["Rent"].median().sort_values())
area=st.selectbox("Area",sorted(df.Area.unique())); bhk=st.slider("BHK",1,4,2); sqft=st.slider("Sqft",300,2500,900)
bath=st.slider("Bathrooms",1,4,2); furn=st.selectbox("Furnishing",["Unfurnished","Semi-Furnished","Fully-Furnished"])
age=st.slider("Age (years)",0,25,5); floor=st.slider("Floor",0,18,3)
if st.button("Predict Rent"):
    inp=pd.DataFrame([[area,bhk,sqft,bath,furn,age,floor]],columns=X.columns)
    st.success(f"Estimated Rent: ₹{int(model.predict(inp)[0]):,} / month")
