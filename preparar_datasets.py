import h5py
import numpy as np
from pathlib import Path

datasets = {
    "sift": "sift-128-euclidean.hdf5",
    "fashion_mnist": "fashion-mnist-784-euclidean.hdf5"
}

cantidad = 50
k = 50

for nombre, archivo in datasets.items():
    carpeta = Path("datasets") / nombre
    carpeta.mkdir(exist_ok=True)

    with h5py.File(Path("datasets") / archivo, "r") as f:

        datos = np.array(f["train"], dtype=np.float32)
        consultas = np.array(f["test"], dtype=np.float32)
        vecinos = np.array(f["neighbors"])

    n, d = datos.shape

    # Seleccionar 50 consultas aleatorias sin repeticion
    rng = np.random.default_rng(25)
    indices = rng.choice(len(consultas), size=cantidad, replace=False)

    # Guardar los vectores a indizar
    with open(carpeta / "datos.bin", "wb") as f:
        np.array([n, d], dtype=np.int32).tofile(f)
        datos.tofile(f)

    # Guardar las consultas seleccionadas
    with open(carpeta / "consultas.bin", "wb") as f:
        consultas[indices].tofile(f)

    # Guardar los indices de las consultas
    np.savetxt(carpeta / "consultas.txt", indices, fmt="%d")

    # Guardar los primeros 50 vecinos reales
    np.savetxt(
        carpeta / "vecinos_reales.txt",
        vecinos[indices, :k],
        fmt="%d"
    )

    print("\nDataset:", nombre)
    print("Vectores:", n)
    print("Dimensiones:", d)
    print("Consultas disponibles:", len(consultas))
    print("Vecinos disponibles por consulta:", vecinos.shape[1])
    print("Consultas seleccionadas:", cantidad)
    print("Vecinos por consulta:", k)
    print("Archivos generados correctamente")