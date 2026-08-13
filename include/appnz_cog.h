#ifndef APPNZ_COG_H
#define APPNZ_COG_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*appnz_cog_predict_fn)(const char *request_json,
                                    char *output_path,
                                    size_t output_path_size,
                                    const char **output_mime,
                                    char *error,
                                    size_t error_size,
                                    void *userdata);

typedef struct {
    const char *name;
    const char *schema_json;
    unsigned port;
    size_t max_request_bytes;
    int remove_output_after_response;
    appnz_cog_predict_fn predict;
    void *userdata;
} appnz_cog_config;

/* Blocking, dependency-free Cog-compatible HTTP server. */
int appnz_cog_serve(const appnz_cog_config *config);

/* Small JSON helpers intended for flat Cog input objects. */
int appnz_json_get_string(const char *json, const char *key,
                          char *out, size_t out_size);
int appnz_json_get_int(const char *json, const char *key, int *out);

/* Decode a base64 data URI to a file. Returns 1 when decoded, 0 when uri is
 * not a data URI, and -1 on malformed input or I/O failure. */
int appnz_data_uri_to_file(const char *uri, const char *path,
                           char *error, size_t error_size);

#ifdef __cplusplus
}
#endif

#endif
