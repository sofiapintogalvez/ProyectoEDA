// Union de los 4 archivos: construir construye el indice y buscar responde una consulta

#include "lorann.h"

void LoRANN::construir(const float* datos_, int n_, int d_, Metrica m)
{
    cargar(datos_, n_, d_, m);
    agrupar();
    entrenar_resumenes();
}

vector<pair<int, float>> LoRANN::buscar(const float* q, int k, int w, int t)
{
    vector<int> cercanos = elegir_grupos(q, w);
    vector<pair<float, int>> cand = puntuar(q, cercanos, t);
    return rerankear(q, cand, k);
}