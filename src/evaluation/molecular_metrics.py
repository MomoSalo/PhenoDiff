from rdkit import Chem
from rdkit.Chem import Descriptors, QED


def canonicalize(smiles):

    if not smiles:
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None or mol.GetNumAtoms() == 0:
            return None

        return Chem.MolToSmiles(
            mol,
            canonical=True
        )

    except Exception:
        return None


def compute_properties(smiles):

    mol = Chem.MolFromSmiles(smiles)

    return {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "QED": QED.qed(mol),
        "NumAtoms": mol.GetNumAtoms(),
        "NumRotatableBonds": (
            Descriptors.NumRotatableBonds(mol)
        )
    }


def generation_metrics(
    generated_smiles,
    training_smiles
):

    reference = {
        canonicalize(s)
        for s in training_smiles
    }

    reference.discard(None)

    canonical = [
        canonicalize(s)
        for s in generated_smiles
    ]

    valid = [
        s for s in canonical
        if s is not None
    ]

    unique = set(valid)

    novel = unique - reference

    return {
        "num_generated": len(generated_smiles),
        "num_valid": len(valid),
        "num_unique": len(unique),
        "num_novel": len(novel),

        "validity": (
            len(valid) / max(len(generated_smiles), 1)
        ),

        "uniqueness": (
            len(unique) / max(len(valid), 1)
        ),

        "novelty": (
            len(novel) / max(len(unique), 1)
        )
    }