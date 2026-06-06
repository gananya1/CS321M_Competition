import modal

app = modal.App("ncf-validate")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch", "sentence-transformers", "datasets",
        "huggingface_hub", "scikit-learn", "scipy", "tqdm",
        "pandas", "pyarrow",
    )
    .pip_install("git+https://github.com/gananya1/torch_measure.git@competition")
    .add_local_dir("competition", remote_path="/competition")
)

volume = modal.Volume.from_name("ncf-outputs")

@app.function(image=image, gpu="A10G", timeout=7200,
              volumes={"/outputs": volume})
def validate():
    import subprocess, shutil, os

    # Copy artifacts into /competition/ where validate.py expects them
    shutil.copy("/outputs/ncf_head.pt",       "/competition/ncf_head.pt")
    shutil.copy("/outputs/subject_cache.pkl", "/competition/subject_cache.pkl")
    shutil.copy("/outputs/ncf_embeddings.pt", "/competition/ncf_embeddings.pt")

    # Run validate.py with /competition as working directory so relative
    # paths like "competition/ncf_embeddings.pt" resolve correctly
    subprocess.run(
        ["python", "/competition/validate.py"],
        check=True,
        cwd="/",   # run from / so "competition/..." resolves to "/competition/..."
    )

    shutil.copy("/competition/ablation_results.txt",
                "/outputs/ablation_results.txt")
    shutil.copy("/competition/ncf_embeddings_noprefix.pt",
                "/outputs/ncf_embeddings_noprefix.pt")

@app.local_entrypoint()
def main():
    validate.remote()
    vol = modal.Volume.from_name("ncf-outputs")
    for name in ("ablation_results.txt",):
        with open(f"competition/{name}", "wb") as f:
            for chunk in vol.read_file(name):
                f.write(chunk)
    print("Done — results in competition/ablation_results.txt")