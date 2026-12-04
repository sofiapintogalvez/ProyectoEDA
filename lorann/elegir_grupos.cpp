// Seleccionar los w grupos donde se va a buscar

#include <algorithm>
#include "lorann.h"

using namespace std;

vector<int> LoRANN::elegir_grupos(const float* q, int w)
{
    if(w > L)
        w = L;

    vector<pair<float, int>> dist(L);   // guardar la puntuacion de cada centroide y su indentificador
    const float* c = centros.data();

    // calcular puntiacion de cada centroide recpecto a q
    for(int l = 0; l < L; l++, c += d)
    {
        if(metrica == Metrica::L2)
            dist[l] = make_pair(centros_sq[l] - 2 * producto(q, c, d), l);

        else
            dist[l] = make_pair(-producto(q, c, d), l);
    }

    partial_sort(dist.begin(), dist.begin() + w, dist.end());   // ordenar los w primeros elementos, los mas cercanos

    vector<int> cercanos(w);
    
    for(int i = 0; i < w; i++)
        cercanos[i] = dist[i].second;

    return cercanos;
}