import streamlit as st

st.set_page_config(page_title="Patient Input", page_icon="📋", layout="wide")

st.title("📋 Patient Data Entry")
st.markdown("Fill in the patient's clinical information below, then click **Run Prediction**.")
st.caption("Leave a number empty if it wasn't measured — the model fills it in with the typical value from its training data.")

with st.form("patient_form"):

    st.subheader("👤 Demographics")
    col1, col2, col3 = st.columns(3)
    with col1:
        age    = st.number_input("Age (years)", 1, 18, None)
    with col2:
        sex    = st.selectbox("Sex", ["male", "female"])
    with col3:
        bmi    = st.number_input("BMI", 10.0, 40.0, None)

    col4, col5 = st.columns(2)
    with col4:
        height = st.number_input("Height (cm)", 50, 200, None)
    with col5:
        weight = st.number_input("Weight (kg)", 10, 120, None)

    st.divider()
    st.subheader("🌡️ Clinical Signs")
    col6, col7, col8 = st.columns(3)
    with col6:
        temp           = st.number_input("Body Temperature (°C)", 35.0, 42.0, None)
        migratory_pain = st.selectbox("Migratory Pain", ["no", "yes"])
        nausea         = st.selectbox("Nausea", ["no", "yes"])
    with col7:
        lower_pain     = st.selectbox("Lower Right Abd Pain", ["no", "yes"])
        coughing_pain  = st.selectbox("Coughing Pain", ["no", "yes"])
        loss_appetite  = st.selectbox("Loss of Appetite", ["no", "yes"])
    with col8:
        peritonitis    = st.selectbox("Peritonitis", ["no", "local", "generalized"])
        rebound        = st.selectbox("Ipsilateral Rebound Tenderness", ["no", "yes"])
        psoas          = st.selectbox("Psoas Sign", ["no", "yes"])

    st.divider()
    st.subheader("🔬 Lab Results")
    col9, col10, col11 = st.columns(3)
    with col9:
        wbc        = st.number_input("WBC Count (×10³/µL)", 1.0, 30.0, None)
        neutrophil = st.number_input("Neutrophil %", 0.0, 100.0, None)
        crp        = st.number_input("CRP (mg/L)", 0.0, 300.0, None)
    with col10:
        rbc        = st.number_input("RBC Count (×10⁶/µL)", 1.0, 8.0, None)
        hemoglobin = st.number_input("Hemoglobin (g/dL)", 5.0, 20.0, None)
        rdw        = st.number_input("RDW (%)", 10.0, 25.0, None)
    with col11:
        thrombocyte = st.number_input("Thrombocyte Count (×10³/µL)", 50.0, 600.0, None)
        alvarado    = st.number_input("Alvarado Score", 0, 10, None)
        paed_score  = st.number_input("Paediatric Appendicitis Score", 0, 10, None)

    st.divider()
    st.subheader("🔍 Ultrasound Findings")
    col12, col13 = st.columns(2)
    with col12:
        us_performed   = st.selectbox("US Performed", ["no", "yes"])
        appendix_on_us = st.selectbox("Appendix Visible on US", ["no", "yes"])
        appendix_diam  = st.number_input("Appendix Diameter (mm)", 0.0, 30.0, None)
    with col13:
        free_fluids    = st.selectbox("Free Fluids", ["no", "yes"])
        target_sign    = st.selectbox("Target Sign", ["no", "yes"])
        appendicolith  = st.selectbox("Appendicolith", ["no", "suspected", "yes"])

    submitted = st.form_submit_button("🔍 Run Prediction", use_container_width=True)

if submitted:
    # Raw values go straight to the pipeline, which does the encoding.
    # Features this form does not ask for are simply left out: the
    # predictor fills them in as NaN, and the pipeline imputes them with
    # the training median / most frequent value. Those are:
    #   Contralateral_Rebound_Tenderness, Ketones_in_Urine, RBC_in_Urine,
    #   WBC_in_Urine, Dysuria, Stool, Appendix_Wall_Layers, Perfusion,
    #   Surrounding_Tissue_Reaction, Pathological_Lymph_Nodes,
    #   Bowel_Wall_Thickening, Conglomerate_of_Bowel_Loops, Ileus,
    #   Coprostasis, Meteorism, Enteritis
    input_dict = {
        "Age"                             : age,
        "BMI"                             : bmi,
        "Sex"                             : sex,
        "Height"                          : height,
        "Weight"                          : weight,
        "Alvarado_Score"                  : alvarado,
        "Paedriatic_Appendicitis_Score"   : paed_score,
        "Appendix_on_US"                  : appendix_on_us,
        "Appendix_Diameter"               : appendix_diam,
        "Migratory_Pain"                  : migratory_pain,
        "Lower_Right_Abd_Pain"            : lower_pain,
        "Coughing_Pain"                   : coughing_pain,
        "Nausea"                          : nausea,
        "Loss_of_Appetite"                : loss_appetite,
        "Body_Temperature"                : temp,
        "WBC_Count"                       : wbc,
        "Neutrophil_Percentage"           : neutrophil,
        "Neutrophilia"                    : None if neutrophil is None else ("yes" if neutrophil > 75 else "no"),
        "RBC_Count"                       : rbc,
        "Hemoglobin"                      : hemoglobin,
        "RDW"                             : rdw,
        "Thrombocyte_Count"               : thrombocyte,
        "CRP"                             : crp,
        "Peritonitis"                     : peritonitis,
        "Psoas_Sign"                      : psoas,
        "Ipsilateral_Rebound_Tenderness"  : rebound,
        "US_Performed"                    : us_performed,
        "Free_Fluids"                     : free_fluids,
        "Target_Sign"                     : target_sign,
        "Appendicolith"                   : appendicolith,
    }

    st.session_state["input_dict"] = input_dict
    st.success("✅ Data submitted! Go to **Risk Dashboard** in the sidebar to see results.")