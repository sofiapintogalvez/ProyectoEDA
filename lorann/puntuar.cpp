// Construir A y B y calcular las puntuaciones aproximadas

#include <algorithm>
#include <cmath>
#include <random>
#include "lorann.h"

using namespace std;

// columnas con longitud igual a 1 y que sean perdendiculares entre si, se usa gram-schmidt
static void ortonormalizar(vector<float>& V, int filas, int cols, mt19937& gen)
{
    normal_distribution<float> normal(0, 1);

    for(int j = 0; j < cols; j++)
    {
        while(true)
        {
            for(int k = 0; k < j; k++)      // para evitar columnas apunten misma direccion
            {
                float s = 0;

                for(int i = 0; i < filas; i++)
                    s += V[(size_t)i * cols + k] * V[(size_t)i * cols + j];

                for(int i = 0; i < filas; i++)
                    V[(size_t)i * cols + j] -= s * V[(size_t)i * cols + k];
            }

            float norma = 0;

            for(int i = 0; i < filas; i++)
                norma += V[(size_t)i * cols + j] * V[(size_t)i * cols + j];

            norma = sqrt(norma);

            if(norma > 1e-6)
            {
                for(int i = 0; i < filas; i++)
                    V[(size_t)i * cols + j] /= norma;

                break;
            }

            for(int i = 0; i < filas; i++)
                V[(size_t)i * cols + j] = normal(gen);
        }
    }
}

// durante construccion indice, prepara matrices de todos los grupos
void LoRANN::entrenar_resumenes()
{
    mt19937 gen(semilla);
    normal_distribution<float> normal(0, 1);

    // consultas de entrenamiento de cada grupo, se usan vectores dataset como consultas de entrenamiento
    vector<vector<int>> entrena(L);
    int wt = max(w_train, 1);

    for(int i = 0; i < n; i++)
    {
        vector<int> cercanos = elegir_grupos(datos + (size_t)i * d, wt);

        for(int l : cercanos)
            entrena[l].push_back(i);
    }

    // para cada grupo construir matrices A y B
    for(int l = 0; l < L; l++)
    {
        Grupo& g = grupos[l];
        int ml = g.ids.size();
        int nl = entrena[l].size();
        g.sq.resize(ml);

        for(int j = 0; j < ml; j++)
        {
            const float* c = datos + (size_t)g.ids[j] * d;      // norma al cuadrado de cada vector del grupo
            g.sq[j] = producto(c, c, d);
        }

        int rango = min(min(r, d), min(ml, nl));    // rango maximo de las matrices
        g.r = rango;

        if(rango == 0)
            continue;

        // matriz y de productos internos entre vectores del grupo y consultas de entrenamiento
        vector<float> Y((size_t)nl * ml);
        float* y = Y.data();

        for(int a = 0; a < nl; a++)
        {
            const float* x = datos + (size_t)entrena[l][a] * d;

            for(int j = 0; j < ml; j++, y++)
                *y = producto(x, datos + (size_t)g.ids[j] * d, d);
        }

        // matrices auxiliares para aproximar componentes de y
        vector<float> V((size_t)ml * rango);
        vector<float> Z((size_t)nl * rango);

        for(float& v : V)
            v = normal(gen);

        ortonormalizar(V, ml, rango, gen);

        // METOFO POTENCIA
        for(int it = 0; it < iter_potencia; it++)
        {
            fill(Z.begin(), Z.end(), 0);

            // multipliacion matrices z = y*v
            for(int a = 0; a < nl; a++)
            {
                const float* fila = &Y[(size_t)a * ml];
                float* z = &Z[(size_t)a * rango];

                for(int j = 0; j < ml; j++)
                {
                    const float* v = &V[(size_t)j * rango];

                    for(int k = 0; k < rango; k++)
                        z[k] += fila[j] * v[k];
                }
            }

            ortonormalizar(Z, nl, rango, gen);
            fill(V.begin(), V.end(), 0);

            // ahora y*z
            for(int a = 0; a < nl; a++)
            {
                const float* fila = &Y[(size_t)a * ml];
                const float* z = &Z[(size_t)a * rango];

                for(int j = 0; j < ml; j++)
                {
                    float* v = &V[(size_t)j * rango];

                    for(int k = 0; k < rango; k++)
                        v[k] += fila[j] * z[k];
                }
            }

            ortonormalizar(V, ml, rango, gen);
        }

        // matrices A y B
        g.A.assign((size_t)d * rango, 0);
        g.B.assign((size_t)rango * ml, 0);

        for(int j = 0; j < ml; j++)
        {
            const float* c = datos + (size_t)g.ids[j] * d;
            const float* v = &V[(size_t)j * rango];
            float* a = g.A.data();

            for(int k = 0; k < d; k++, a += rango)
                for(int m = 0; m < rango; m++)
                    a[m] += c[k] * v[m];

            for(int m = 0; m < rango; m++)
                g.B[(size_t)m * ml + j] = v[m];
        }
    }
}

// estima los productos internos y se queda con los t mejores candidatos
vector<pair<float, int>> LoRANN::puntuar(const float* q, const vector<int>& cercanos, int t)
{
    vector<pair<float, int>> cand;
    vector<float> u, yhat;

    for(int l : cercanos)
    {
        const Grupo& g = grupos[l];
        int ml = g.ids.size();
        int rango = g.r;

        if(ml == 0)
            continue;

        if(rango == 0)      // grupo sin resumen, puntaje exacto
        {
            for(int j = 0; j < ml; j++)
            {
                float p = producto(q, datos + (size_t)g.ids[j] * d, d);
                cand.push_back(make_pair(metrica == Metrica::L2 ? g.sq[j] - 2 * p : -p, g.ids[j]));
            }

            continue;
        }

        u.assign(rango, 0);
        const float* a = g.A.data();

        for(int k = 0; k < d; k++, a += rango)
            for(int m = 0; m < rango; m++)
                u[m] += q[k] * a[m];

        // un numero por cada vector del grupo, el producto interno estimado
        yhat.assign(ml, 0);
        const float* b = g.B.data();

        for(int m = 0; m < rango; m++, b += ml)
            for(int j = 0; j < ml; j++)
                yhat[j] += u[m] * b[j];

        // calcular puntacion aprox de cada vector
        for(int j = 0; j < ml; j++)
        {
            float puntaje = (metrica == Metrica::L2) ? g.sq[j] - 2 * yhat[j] : -yhat[j];
            cand.push_back(make_pair(puntaje, g.ids[j]));
        }
    }

    // t mejores candidatos
    if(t > (int)cand.size())
        t = cand.size();

    nth_element(cand.begin(), cand.begin() + t, cand.end());
    cand.resize(t);

    return cand;
}