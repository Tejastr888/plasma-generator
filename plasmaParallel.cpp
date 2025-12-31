#include <stdio.h>
#include <math.h>
#include <omp.h> // [1] Include OpenMP for parallel processing

// --- Structs and Math Operators (Same as before) ---
struct vec4 {
    float x, y, z, w;
    vec4(float x = 0, float y = 0, float z = 0, float w = 0): x(x), y(y), z(z), w(w) {}
};

struct vec2 {
    float x, y;
    vec2(float x = 0, float y = 0): x(x), y(y) {}
    vec2 yx() const { return vec2(y, x); }
    vec4 xyyx() const { return vec4(x, y, y, x); }
};

// Standard math operator overloads (allow us to do vec2 + vec2, etc.)
vec2 operator *(const vec2 &a, float s) { return vec2(a.x*s, a.y*s); }
vec2 operator +(const vec2 &a, float s) { return vec2(a.x+s, a.y+s); }
vec2 operator *(float s, const vec2 &a) { return a*s; }
vec2 operator -(const vec2 &a, const vec2 &b) { return vec2(a.x-b.x, a.y-b.y); }
vec2 operator +(const vec2 &a, const vec2 &b) { return vec2(a.x+b.x, a.y+b.y); }
vec2 operator *(const vec2 &a, const vec2 &b) { return vec2(a.x*b.x, a.y*b.y); }
vec2 operator /(const vec2 &a, float s) { return vec2(a.x/s, a.y/s); }
float dot(const vec2 &a, const vec2 &b) { return a.x*b.x + a.y*b.y; }
vec2 abs(const vec2 &a) { return vec2(fabsf(a.x), fabsf(a.y)); } 
vec2 &operator +=(vec2 &a, const vec2 &b) { a = a + b; return a; }
vec2 &operator +=(vec2 &a, float s) { a = a + s; return a; }
vec2 cos(const vec2 &a) { return vec2(cosf(a.x), cosf(a.y)); } 
vec4 sin(const vec4 &a) { return vec4(sinf(a.x), sinf(a.y), sinf(a.z), sinf(a.w)); } 
vec4 exp(const vec4 &a) { return vec4(expf(a.x), expf(a.y), expf(a.z), expf(a.w)); } 
vec4 tanh(const vec4 &a) { return vec4(tanhf(a.x), tanhf(a.y), tanhf(a.z), tanhf(a.w)); } 
vec4 operator +(const vec4 &a, float s) { return vec4(a.x+s, a.y+s, a.z+s, a.w+s); }
vec4 operator *(const vec4 &a, float s) { return vec4(a.x*s, a.y*s, a.z*s, a.w*s); }
vec4 operator *(float s, const vec4 &a) { return a*s; }
vec4 operator +(const vec4 &a, const vec4 &b) { return vec4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w); }
vec4 &operator +=(vec4 &a, const vec4 &b) { a = a + b; return a; }
vec4 operator -(float s, const vec4 &a) { return vec4(s-a.x, s-a.y, s-a.z, s-a.w); }
vec4 operator /(const vec4 &a, const vec4 &b) { return vec4(a.x/b.x, a.y/b.y, a.z/b.z, a.w/b.w); }

int main()
{
    // [2] #pragma omp parallel for
    // This tells the compiler: "Distribute the iterations of the following loop 
    // across all available CPU cores."
    #pragma omp parallel for
    for (int i = 0; i < 240; ++i) {
        
        // [3] Variable Isolation
        // We moved 'buf' INSIDE the loop. In parallel code, every thread needs 
        // its own memory for temporary data, otherwise they overwrite each other.
        char buf[256]; 
        
        snprintf(buf, sizeof(buf), "output-%03d.ppm", i);
        
        // We also check if file opening failed (good practice)
        FILE *f = fopen(buf, "wb");
        if (!f) continue;

        int w = 16*60; // 960 pixels wide
        int h = 9*60;  // 540 pixels tall

        // Write PPM Header (P6 = Binary Color, Width, Height, Max Color Value)
        fprintf(f, "P6\n%d %d\n255\n", w, h);

        vec2 r = {(float)w, (float)h};
        float t = ((float)i/240)*2*M_PI; // Calculate time for this frame

        // Loop over every pixel
        for (int y = 0; y < h; ++y){
            for (int x = 0; x < w; ++x) {
                // --- The Magic Math ---
                // This is the "shader" code from XorDev.
                vec4 o;
                vec2 FC = {(float)x, (float)y};
                
                // 1. Normalize coordinates (center 0,0)
                vec2 p=(FC*2.-r)/r.y, l, i_loop, v=p*(l+=4.-4.*abs(.7-dot(p,p)));
                
                // 2. Iterative loop (fractal generation)
                for(;i_loop.y++<8.;o+=(sin(v.xyyx())+1.)*abs(v.x-v.y))
                    v+=cos(v.yx()*i_loop.y+i_loop+t)/i_loop.y+.7;
                
                // 3. Color mapping
                o=tanh(5.*exp(l.x-4.-p.y*vec4(-1,1,2,0))/o);
                // ----------------------

                // Write the RGB values (converting 0.0-1.0 float to 0-255 byte)
                fputc((unsigned char)(o.x * 255), f); // Red
                fputc((unsigned char)(o.y * 255), f); // Green
                fputc((unsigned char)(o.z * 255), f); // Blue
            }
        }
        fclose(f);
        
        // [4] Thread-safe printing
        // Printing from multiple threads can get messy. 
        // We use a critical section to ensure lines don't get jumbled, 
        // or just accept slightly messy logs for speed. 
        // Here we just print.
        #pragma omp critical
        printf("Generated %s (Thread %d)\n", buf, omp_get_thread_num());
    }
    return 0;
}
