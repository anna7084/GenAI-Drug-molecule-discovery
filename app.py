# app.py
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors

# Import the fixed generation module
from debug_generate import generate_molecules

# Page configuration
st.set_page_config(page_title="Drug Discovery Assistant", layout="wide")
st.title("Drug Discovery Assistant")

# Create tabs
tabs = st.tabs(["Generate Molecules", "Molecule Properties", "About"])

# -------------------- Tab 1: Generate Molecules --------------------
with tabs[0]:
    st.header("Generate Drug-like Molecules")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Generation Parameters")
        num_molecules = st.slider("Number of molecules to generate", 1, 10, 4)
    
    with col2:
        st.subheader("Property Filters")
        min_mw, max_mw = st.columns(2)
        min_logp, max_logp = st.columns(2)

        mw_min = min_mw.number_input("Min MW", 0.0, 500.0, 100.0)
        mw_max = max_mw.number_input("Max MW", 100.0, 1000.0, 500.0)
        
        logp_min = min_logp.number_input("Min LogP", -10.0, 5.0, -3.0)
        logp_max = max_logp.number_input("Max LogP", -3.0, 10.0, 5.0)

    generate_btn = st.button("Generate Molecules", type="primary")
    
    if generate_btn:
        with st.spinner("Generating molecules... This may take a moment."):
            try:
                # Use the robust molecule generation function
                molecules = generate_molecules(
                    num_molecules=num_molecules,
                    mw_range=(mw_min, mw_max),
                    logp_range=(logp_min, logp_max)
                )
                
                if not molecules:
                    st.warning("No molecules matching your criteria were generated. Try relaxing your property filters.")
                else:
                    st.success(f"Generated {len(molecules)} molecules!")
                    
                    # Display molecules in a grid
                    for i in range(0, len(molecules), 3):
                        cols = st.columns(3)
                        for j in range(3):
                            if i + j < len(molecules):
                                smi, mol, props = molecules[i + j]
                                with cols[j]:
                                    st.image(Draw.MolToImage(mol, size=(300, 200)))
                                    st.code(smi)
                                    st.write(f"**MW**: {props['mw']:.1f} | **LogP**: {props['logp']:.1f}")
                                    st.write(f"**H-Don**: {props['h_donors']} | **H-Acc**: {props['h_acceptors']}")
                                    
                                    # Add download button for each molecule
                                    mol_block = Chem.MolToMolBlock(mol)
                                    st.download_button(
                                        label="Download MOL",
                                        data=mol_block,
                                        file_name=f"molecule_{i+j}.mol",
                                        mime="chemical/x-mdl-molfile"
                                    )
            except Exception as e:
                st.error(f"Error generating molecules: {str(e)}")
                st.info("Using fallback generation method with sample molecules.")
                # Try one more time with completely open parameters
                molecules = generate_molecules(num_molecules=num_molecules)
                if molecules:
                    st.success(f"Generated {len(molecules)} sample molecules instead.")
                    for i, (smi, mol, props) in enumerate(molecules):
                        st.image(Draw.MolToImage(mol, size=(300, 200)))
                        st.code(smi)
                        st.write(f"**MW**: {props['mw']:.1f} | **LogP**: {props['logp']:.1f}")


with tabs[1]:
    st.header("Analyze Molecule Properties")
    
    smi_input = st.text_input("Enter SMILES string (e.g., 'CC(=O)Oc1ccccc1C(=O)O' for Aspirin)")
    
    if st.button("Analyze Properties"):
        if not smi_input:
            st.warning("Please enter a SMILES string.")
        else:
            mol = Chem.MolFromSmiles(smi_input)
            if mol is None:
                st.error("Invalid SMILES string. Please check your input.")
                st.info("Try a simple example like 'c1ccccc1' for benzene")
            else:
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    st.image(Draw.MolToImage(mol, size=(300, 250)))
                    
                with col2:
                    mw = Descriptors.MolWt(mol)
                    logp = Descriptors.MolLogP(mol)
                    h_donors = Descriptors.NumHDonors(mol)
                    h_acceptors = Descriptors.NumHAcceptors(mol)
                    rotatable_bonds = Descriptors.NumRotatableBonds(mol)
                    tpsa = Descriptors.TPSA(mol)
                    
                    st.write("## Basic Properties")
                    st.write(f"**Molecular Weight**: {mw:.2f}")
                    st.write(f"**LogP**: {logp:.2f}")
                    st.write(f"**H-Bond Donors**: {h_donors}")
                    st.write(f"**H-Bond Acceptors**: {h_acceptors}")
                    st.write(f"**Rotatable Bonds**: {rotatable_bonds}")
                    st.write(f"**Topological Polar Surface Area**: {tpsa:.2f}")
                    
                    # Lipinski's Rule of Five analysis
                    violations = 0
                    if mw > 500: violations += 1
                    if logp > 5: violations += 1
                    if h_donors > 5: violations += 1
                    if h_acceptors > 10: violations += 1
                    
                    st.write("## Drug-likeness")
                    st.write(f"**Lipinski violations**: {violations}/4")
                    
                    if violations == 0:
                        st.success("✅ Passes Lipinski's Rule of Five (drug-like)")
                    elif violations == 1:
                        st.info("🟡 One violation of Lipinski's Rule (still likely drug-like)")
                    else:
                        st.warning(f"⚠️ {violations} violations of Lipinski's Rule (less likely to be drug-like)")

with tabs[2]:
    st.header("About This Drug Discovery Assistant")
    
    st.markdown("""
    ### Overview
    This tool demonstrates how machine learning can be used in drug discovery. While professional drug 
    discovery involves much more sophisticated approaches, this app shows the basic concept of generating 
    and analyzing potential drug molecules.
    
    ### Features
    - **Generate drug-like molecules** with controllable properties
    - **Analyze molecular properties** of existing compounds
    - **Molecular visualizations** using RDKit
    
    ### Usage Examples
    - **Exploring chemical space** to find molecules with specific property ranges
    - **Analyzing existing drugs** to understand their physicochemical properties
    - **Educational tool** for learning about medicinal chemistry principles
    
    ### Lipinski's Rule of Five
    This app uses Lipinski's Rule of Five to assess drug-likeness:
    1. Molecular weight < 500 Daltons
    2. LogP (lipophilicity) < 5
    3. Hydrogen bond donors < 5
    4. Hydrogen bond acceptors < 10
    
    Molecules violating more than one of these rules may have poor absorption or permeability.
    
    ### Technical Notes
    - Molecule generation uses a database of known drug-like compounds
    - Properties are calculated using RDKit's descriptors
    - Visualization uses RDKit's molecule drawing capabilities
    """)
    
    st.info("This is a demonstration app and should not be used for actual drug development.")