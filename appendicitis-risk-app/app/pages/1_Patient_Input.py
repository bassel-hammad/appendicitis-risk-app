import streamlit as st

st.set_page_config(page_title="Patient Input", page_icon="📋", layout="wide")

st.title("📋 Patient Data Entry")
st.markdown("Fill in the patient's clinical information below, then click **Run Prediction**.")

with st.form("patient_form"):

    st.subheader("👤 Demographics")
    col1, col2, col3 = st.columns(3)
    with col1:
        age    = st.number_input("Age (years)", 1, 18, 10)
    with col2:
        sex    = st.selectbox("Sex", ["male", "female"])
    with col3:
        bmi    = st.number_input("BMI", 10.0, 40.0, 18.0)

    col4, col5 = st.columns(2)
    with col4:
        height = st.number_input("Height (cm)", 50, 200, 140)
    with col5:
        weight = st.number_input("Weight (kg)", 10, 120, 40)

    st.divider()
    st.subheader("🌡️ Clinical Signs")
    col6, col7, col8 = st.columns(3)
    with col6:
        temp           = st.number_input("Body Temperature (°C)", 35.0, 42.0, 37.0)
        migratory_pain = st.selectbox("Migratory Pain", ["yes", "no"])
        nausea         = st.selectbox("Nausea", ["yes", "no"])
    with col7:
        lower_pain     = st.selectbox("Lower Right Abd Pain", ["yes", "no"])
        coughing_pain  = st.selectbox("Coughing Pain", ["yes", "no"])
        loss_appetite  = st.selectbox("Loss of Appetite", ["yes", "no"])
    with col8:
        peritonitis    = st.selectbox("Peritonitis", ["yes", "no"])
        rebound        = st.selectbox("Ipsilateral Rebound Tenderness", ["yes", "no"])
        psoas          = st.selectbox("Psoas Sign", ["yes", "no"])

    st.divider()
    st.subheader("🔬 Lab Results")
    col9, col10, col11 = st.columns(3)
    with col9:
        wbc        = st.number_input("WBC Count (×10³/µL)", 1.0, 30.0, 8.0)
        neutrophil = st.number_input("Neutrophil %", 0.0, 100.0, 60.0)
        crp        = st.number_input("CRP (mg/L)", 0.0, 300.0, 5.0)
    with col10:
        rbc        = st.number_input("RBC Count (×10⁶/µL)", 1.0, 8.0, 4.5)
        hemoglobin = st.number_input("Hemoglobin (g/dL)", 5.0, 20.0, 12.0)
        rdw        = st.number_input("RDW (%)", 10.0, 25.0, 13.0)
    with col11:
        thrombocyte = st.number_input("Thrombocyte Count (×10³/µL)", 50.0, 600.0, 250.0)
        alvarado    = st.number_input("Alvarado Score", 0, 10, 5)
        paed_score  = st.number_input("Paediatric Appendicitis Score", 0, 10, 5)

    st.divider()
    st.subheader("🔍 Ultrasound Findings")
    col12, col13 = st.columns(2)
    with col12:
        us_performed   = st.selectbox("US Performed", ["yes", "no"])
        appendix_on_us = st.selectbox("Appendix Visible on US", ["yes", "no"])
        appendix_diam  = st.number_input("Appendix Diameter (mm)", 0.0, 30.0, 6.0)
    with col13:
        free_fluids    = st.selectbox("Free Fluids", ["yes", "no"])
        target_sign    = st.selectbox("Target Sign", ["yes", "no"])
        appendicolith  = st.selectbox("Appendicolith", ["yes", "no"])

    submitted = st.form_submit_button("🔍 Run Prediction", use_container_width=True)

if submitted:
    # Map yes/no to 1/0
    def yn(val): return 1 if val == "yes" else 0
    def sex_enc(val): return 1 if val == "male" else 0

    input_dict = {
        "Age"                             : age,
        "BMI"                             : bmi,
        "Sex"                             : sex_enc(sex),
        "Height"                          : height,
        "Weight"                          : weight,
        "Alvarado_Score"                  : alvarado,
        "Paedriatic_Appendicitis_Score"   : paed_score,
        "Appendix_on_US"                  : yn(appendix_on_us),
        "Appendix_Diameter"               : appendix_diam,
        "Migratory_Pain"                  : yn(migratory_pain),
        "Lower_Right_Abd_Pain"            : yn(lower_pain),
        "Contralateral_Rebound_Tenderness": 0,
        "Coughing_Pain"                   : yn(coughing_pain),
        "Nausea"                          : yn(nausea),
        "Loss_of_Appetite"                : yn(loss_appetite),
        "Body_Temperature"                : temp,
        "WBC_Count"                       : wbc,
        "Neutrophil_Percentage"           : neutrophil,
        "Segmented_Neutrophils"           : 0,
        "Neutrophilia"                    : 1 if neutrophil > 75 else 0,
        "RBC_Count"                       : rbc,
        "Hemoglobin"                      : hemoglobin,
        "RDW"                             : rdw,
        "Thrombocyte_Count"               : thrombocyte,
        "Ketones_in_Urine"                : 0,
        "RBC_in_Urine"                    : 0,
        "WBC_in_Urine"                    : 0,
        "CRP"                             : crp,
        "Dysuria"                         : 0,
        "Stool"                           : 0,
        "Peritonitis"                     : yn(peritonitis),
        "Psoas_Sign"                      : yn(psoas),
        "Ipsilateral_Rebound_Tenderness"  : yn(rebound),
        "US_Performed"                    : yn(us_performed),
        "Free_Fluids"                     : yn(free_fluids),
        "Appendix_Wall_Layers"            : 0,
        "Target_Sign"                     : yn(target_sign),
        "Appendicolith"                   : yn(appendicolith),
        "Perfusion"                       : 0,
        "Surrounding_Tissue_Reaction"     : 0,
        "Pathological_Lymph_Nodes"        : 0,
        "Bowel_Wall_Thickening"           : 0,
        "Conglomerate_of_Bowel_Loops"     : 0,
        "Ileus"                           : 0,
        "Coprostasis"                     : 0,
        "Meteorism"                       : 0,
        "Enteritis"                       : 0,
        "Gynecological_Findings"          : 0,
    }

    st.session_state["input_dict"] = input_dict
    st.success("✅ Data submitted! Go to **Risk Dashboard** in the sidebar to see results.")