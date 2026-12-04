// Re-ranking de los t candidatos y se devuelven los k mejores

#include <algorithm>
#include "lorann.h"

using namespace std;

// distancia exacta a cada candidato
vector<pair<int, float>> LoRANN::rerankear(const float* q, const vector<pair<float, int>>& cand, int k)
{
    vector<pair<float, int>> exacta;
    exacta.reserve(cand.size());

    for(const pair<float, int>& p : cand)
    {
        const float* x = datos + (size_t)p.second * d;

        if(metrica == Metrica::L2)
            exacta.push_back(make_pair(distancia2(q, x, d), p.second));

        else
            exacta.push_back(make_pair(-producto(q, x, d), p.second));
    }

    if(k > (int)exacta.size())
        k = exacta.size();

    partial_sort(exacta.begin(), exacta.begin() + k, exacta.end());     // ordenar los k primeros elementos

    // se devuelve (id, distancia exacta) de los k mejores
    vector<pair<int, float>> mejores(k);
    
    for(int i = 0; i < k; i++)
        mejores[i] = make_pair(exacta[i].second, exacta[i].first);

    return mejores;
}