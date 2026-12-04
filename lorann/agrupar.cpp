// Kmeans para repartir los vectores en L grupos segun su parecido

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include "lorann.h"

using namespace std;

// para hallar el indice del centroide mas cercano a x
static int centro_cercano(const float* x, const float* centros, const float* centros_sq, int L, int d, bool ip)
{
    float mejor = numeric_limits<float>::max();
    int pos = 0;
    const float* c = centros;

    for(int l = 0; l < L; l++, c += d)
    {
        float v;

        if(ip)
            v = -producto(x, c, d);

        else
            v = centros_sq[l] - 2 * producto(x, c, d);

        if(v < mejor)
        {
            mejor = v;
            pos = l;
        }
    }

    return pos;
}

static void calcular_normas(const float* centros, float* centros_sq, int L, int d)
{
    const float* c = centros;

    for(int l = 0; l < L; l++, c += d)
        centros_sq[l] = producto(c, c, d);
}

void LoRANN::agrupar()
{
    if(L > n)
        L = n;

    // muestra aleatoria para entrenar kmeans
    mt19937 gen(semilla);
    bool ip = (metrica == Metrica::IP);
    vector<int> ids(n);
    iota(ids.begin(), ids.end(), 0);
    shuffle(ids.begin(), ids.end(), gen);

    int m = (int)min((long long)n, (long long)muestra_kmeans * L);
    ids.resize(m);

    // inicializar centroides, L vectores seleccionados
    centros.assign((size_t)L * d, 0);
    centros_sq.assign(L, 0);

    for(int l = 0; l < L; l++)
    {
        const float* x = datos + (size_t)ids[l] * d;
        copy(x, x + d, &centros[(size_t)l * d]);
    }

    // asignar cada punto al centroide mas cercano y actualizarlos
    vector<int> asig(m);

    for(int it = 0; it < iter_kmeans; it++)
    {
        calcular_normas(centros.data(), centros_sq.data(), L, d);

        for(int i = 0; i < m; i++)
            asig[i] = centro_cercano(datos + (size_t)ids[i] * d, centros.data(), centros_sq.data(), L, d, ip);

        vector<float> sumas((size_t)L * d, 0);      // para acumular la suma de los vectores de cada grupo
        vector<int> cuenta(L, 0);       // cuantos vectores tiene cada grupo

        for(int i = 0; i < m; i++)
        {
            const float* x = datos + (size_t)ids[i] * d;
            float* s = &sumas[(size_t)asig[i] * d];

            for(const float* p = x; p < x + d; p++, s++)
                *s += *p;

            cuenta[asig[i]]++;
        }

        for(int l = 0; l < L; l++)
        {
            float* c = &centros[(size_t)l * d];

            if(cuenta[l] == 0)      // grupo vacio, se reinicia en un punto al azar de la muestra
            {
                const float* x = datos + (size_t)ids[gen() % m] * d;
                copy(x, x + d, c);
            }
            else
            {
                const float* s = &sumas[(size_t)l * d];

                for(float* p = c; p < c + d; p++, s++)
                    *p = *s / cuenta[l];
            }

            if(ip)      // kmeans esferico, el centro se deja con norma 1
            {
                float norma = sqrt(producto(c, c, d));

                if(norma > 0)
                {
                    for(float* p = c; p < c + d; p++)
                        *p /= norma;
                }
            }
        }
    }

    calcular_normas(centros.data(), centros_sq.data(), L, d);

    // asignar todos los vectores del dataset al centroide mas cercano
    grupos.assign(L, Grupo());

    for(int i = 0; i < n; i++)
    {
        int l = centro_cercano(datos + (size_t)i * d, centros.data(), centros_sq.data(), L, d, ip);
        grupos[l].ids.push_back(i);
    }
}