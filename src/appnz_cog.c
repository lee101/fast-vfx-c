#define _POSIX_C_SOURCE 200809L

#include "appnz_cog.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { HEADER_LIMIT = 65536, STREAM_CHUNK = 49152 };

static int write_all(int fd, const void *data, size_t length) {
    const unsigned char *cursor = data;
    while (length != 0) {
        ssize_t written = write(fd, cursor, length);
        if (written < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (written == 0) return -1;
        cursor += (size_t)written;
        length -= (size_t)written;
    }
    return 0;
}

static const char *status_text(int status) {
    switch (status) {
        case 200: return "OK";
        case 400: return "Bad Request";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 500: return "Internal Server Error";
        default: return "Error";
    }
}

static int send_headers(int fd, int status, const char *type, size_t length) {
    char header[512];
    int count = snprintf(header, sizeof(header),
                         "HTTP/1.1 %d %s\r\n"
                         "Content-Type: %s\r\n"
                         "Content-Length: %zu\r\n"
                         "Cache-Control: no-store\r\n"
                         "Connection: close\r\n\r\n",
                         status, status_text(status), type, length);
    if (count < 0 || (size_t)count >= sizeof(header)) return -1;
    return write_all(fd, header, (size_t)count);
}

static void send_text(int fd, int status, const char *type, const char *body) {
    size_t length = strlen(body);
    if (send_headers(fd, status, type, length) == 0)
        (void)write_all(fd, body, length);
}

static size_t json_escape(const char *src, char *dst, size_t capacity) {
    size_t used = 0;
    for (; *src != '\0'; ++src) {
        const char *replacement = NULL;
        char escaped[7];
        size_t count = 1;
        unsigned char c = (unsigned char)*src;
        if (c == '"') replacement = "\\\"";
        else if (c == '\\') replacement = "\\\\";
        else if (c == '\n') replacement = "\\n";
        else if (c == '\r') replacement = "\\r";
        else if (c == '\t') replacement = "\\t";
        else if (c < 0x20) {
            (void)snprintf(escaped, sizeof(escaped), "\\u%04x", c);
            replacement = escaped;
        }
        if (replacement != NULL) count = strlen(replacement);
        if (dst != NULL && used + count < capacity) {
            if (replacement != NULL) memcpy(dst + used, replacement, count);
            else dst[used] = (char)c;
        }
        used += count;
    }
    if (dst != NULL && capacity != 0) dst[used < capacity ? used : capacity - 1] = '\0';
    return used;
}

static void send_json_error(int fd, int status, const char *message) {
    char escaped[1024];
    char body[1200];
    json_escape(message, escaped, sizeof(escaped));
    (void)snprintf(body, sizeof(body),
                   "{\"status\":\"failed\",\"output\":null,\"error\":\"%s\"}",
                   escaped);
    send_text(fd, status, "application/json", body);
}

static const char *skip_space(const char *cursor) {
    while (*cursor != '\0' && isspace((unsigned char)*cursor)) ++cursor;
    return cursor;
}

static const char *find_json_value(const char *json, const char *key) {
    size_t key_len = strlen(key);
    const char *cursor = json;
    while ((cursor = strchr(cursor, '"')) != NULL) {
        ++cursor;
        if (strncmp(cursor, key, key_len) == 0 && cursor[key_len] == '"') {
            const char *after = skip_space(cursor + key_len + 1);
            if (*after == ':') return skip_space(after + 1);
        }
        const char *end = strchr(cursor, '"');
        if (end == NULL) break;
        cursor = end + 1;
    }
    return NULL;
}

int appnz_json_get_string(const char *json, const char *key,
                          char *out, size_t out_size) {
    const char *cursor = find_json_value(json, key);
    size_t used = 0;
    if (cursor == NULL || *cursor != '"' || out_size == 0) return 0;
    ++cursor;
    while (*cursor != '\0' && *cursor != '"') {
        unsigned char c = (unsigned char)*cursor++;
        if (c == '\\') {
            c = (unsigned char)*cursor++;
            if (c == 'n') c = '\n';
            else if (c == 'r') c = '\r';
            else if (c == 't') c = '\t';
            else if (c == 'b') c = '\b';
            else if (c == 'f') c = '\f';
            else if (c == 'u') {
                /* Media URLs never need unicode escapes. Consume a valid one
                 * and retain a visible placeholder instead of corrupting JSON. */
                for (int i = 0; i < 4 && isxdigit((unsigned char)*cursor); ++i) ++cursor;
                c = '?';
            }
        }
        if (used + 1 >= out_size) return 0;
        out[used++] = (char)c;
    }
    if (*cursor != '"') return 0;
    out[used] = '\0';
    return 1;
}

int appnz_json_get_int(const char *json, const char *key, int *out) {
    const char *cursor = find_json_value(json, key);
    char *tail = NULL;
    long value;
    if (cursor == NULL || out == NULL) return 0;
    errno = 0;
    value = strtol(cursor, &tail, 10);
    if (errno != 0 || tail == cursor || value < INT32_MIN || value > INT32_MAX) return 0;
    *out = (int)value;
    return 1;
}

static int b64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

int appnz_data_uri_to_file(const char *uri, const char *path,
                           char *error, size_t error_size) {
    const char *comma;
    FILE *file;
    int values[4];
    int count = 0;
    if (strncmp(uri, "data:", 5) != 0) return 0;
    comma = strchr(uri, ',');
    if (comma == NULL || comma - uri < 7 || strstr(uri, ";base64") == NULL || strstr(uri, ";base64") > comma) {
        (void)snprintf(error, error_size, "input data URI must use base64 encoding");
        return -1;
    }
    file = fopen(path, "wb");
    if (file == NULL) {
        (void)snprintf(error, error_size, "cannot create input file: %s", strerror(errno));
        return -1;
    }
    for (const unsigned char *cursor = (const unsigned char *)(comma + 1); *cursor != '\0'; ++cursor) {
        if (isspace(*cursor)) continue;
        if (*cursor == '=') values[count++] = -2;
        else {
            int value = b64_value(*cursor);
            if (value < 0) {
                fclose(file);
                unlink(path);
                (void)snprintf(error, error_size, "invalid base64 input");
                return -1;
            }
            values[count++] = value;
        }
        if (count == 4) {
            unsigned char bytes[3];
            if (values[0] < 0 || values[1] < 0) goto malformed;
            bytes[0] = (unsigned char)((values[0] << 2) | (values[1] >> 4));
            if (fwrite(bytes, 1, 1, file) != 1) goto io_error;
            if (values[2] != -2) {
                if (values[2] < 0) goto malformed;
                bytes[1] = (unsigned char)((values[1] << 4) | (values[2] >> 2));
                if (fwrite(bytes + 1, 1, 1, file) != 1) goto io_error;
                if (values[3] != -2) {
                    if (values[3] < 0) goto malformed;
                    bytes[2] = (unsigned char)((values[2] << 6) | values[3]);
                    if (fwrite(bytes + 2, 1, 1, file) != 1) goto io_error;
                }
            }
            count = 0;
        }
    }
    if (count != 0) goto malformed;
    if (fclose(file) != 0) {
        (void)snprintf(error, error_size, "cannot finish input file: %s", strerror(errno));
        unlink(path);
        return -1;
    }
    return 1;

malformed:
    fclose(file);
    unlink(path);
    (void)snprintf(error, error_size, "malformed base64 input");
    return -1;
io_error:
    fclose(file);
    unlink(path);
    (void)snprintf(error, error_size, "cannot write input file: %s", strerror(errno));
    return -1;
}

static const char B64[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static size_t b64_encode(const unsigned char *src, size_t length, char *dst) {
    size_t in = 0, out = 0;
    while (in + 3 <= length) {
        uint32_t value = ((uint32_t)src[in] << 16) |
                         ((uint32_t)src[in + 1] << 8) | src[in + 2];
        dst[out++] = B64[(value >> 18) & 63];
        dst[out++] = B64[(value >> 12) & 63];
        dst[out++] = B64[(value >> 6) & 63];
        dst[out++] = B64[value & 63];
        in += 3;
    }
    if (in < length) {
        uint32_t value = (uint32_t)src[in] << 16;
        dst[out++] = B64[(value >> 18) & 63];
        if (in + 1 < length) {
            value |= (uint32_t)src[in + 1] << 8;
            dst[out++] = B64[(value >> 12) & 63];
            dst[out++] = B64[(value >> 6) & 63];
            dst[out++] = '=';
        } else {
            dst[out++] = B64[(value >> 12) & 63];
            dst[out++] = '=';
            dst[out++] = '=';
        }
    }
    return out;
}

static int send_prediction_file(int fd, const char *path, const char *mime) {
    struct stat st;
    FILE *file;
    unsigned char input[STREAM_CHUNK];
    char encoded[(STREAM_CHUNK / 3) * 4 + 8];
    const char *prefix_a = "{\"status\":\"succeeded\",\"error\":null,\"output\":\"data:";
    const char *prefix_b = ";base64,";
    const char *suffix = "\"}";
    size_t b64_length, total;
    if (stat(path, &st) != 0 || st.st_size <= 0) return -1;
    file = fopen(path, "rb");
    if (file == NULL) return -1;
    b64_length = 4 * (((size_t)st.st_size + 2) / 3);
    total = strlen(prefix_a) + strlen(mime) + strlen(prefix_b) + b64_length + strlen(suffix);
    if (send_headers(fd, 200, "application/json", total) != 0 ||
        write_all(fd, prefix_a, strlen(prefix_a)) != 0 ||
        write_all(fd, mime, strlen(mime)) != 0 ||
        write_all(fd, prefix_b, strlen(prefix_b)) != 0) {
        fclose(file);
        return -1;
    }
    for (;;) {
        size_t got = fread(input, 1, sizeof(input), file);
        if (got == 0) break;
        size_t made = b64_encode(input, got, encoded);
        if (write_all(fd, encoded, made) != 0) {
            fclose(file);
            return -1;
        }
    }
    fclose(file);
    return write_all(fd, suffix, strlen(suffix));
}

static long parse_content_length(const char *headers) {
    const char *line = strstr(headers, "\r\n");
    if (line == NULL) return -1;
    line += 2;
    while (*line != '\0' && strncmp(line, "\r\n", 2) != 0) {
        const char *end = strstr(line, "\r\n");
        if (end == NULL) return -1;
        if ((size_t)(end - line) > 15 && strncasecmp(line, "Content-Length:", 15) == 0) {
            char *tail;
            long value = strtol(skip_space(line + 15), &tail, 10);
            return tail == line + 15 || value < 0 ? -1 : value;
        }
        line = end + 2;
    }
    return 0;
}

static char *read_request(int fd, size_t max_body, size_t *header_size, size_t *body_size) {
    size_t capacity = HEADER_LIMIT, used = 0;
    char *request = malloc(capacity + 1);
    char *boundary = NULL;
    long content_length;
    if (request == NULL) return NULL;
    while (boundary == NULL) {
        ssize_t got;
        if (used == capacity) {
            free(request);
            errno = EOVERFLOW;
            return NULL;
        }
        got = read(fd, request + used, capacity - used);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            free(request);
            return NULL;
        }
        used += (size_t)got;
        request[used] = '\0';
        boundary = strstr(request, "\r\n\r\n");
    }
    *header_size = (size_t)(boundary + 4 - request);
    content_length = parse_content_length(request);
    if (content_length < 0 || (size_t)content_length > max_body) {
        free(request);
        errno = content_length < 0 ? EINVAL : EFBIG;
        return NULL;
    }
    *body_size = (size_t)content_length;
    if (*header_size + *body_size > capacity) {
        char *grown = realloc(request, *header_size + *body_size + 1);
        if (grown == NULL) {
            free(request);
            return NULL;
        }
        request = grown;
    }
    while (used < *header_size + *body_size) {
        ssize_t got = read(fd, request + used, *header_size + *body_size - used);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) {
            free(request);
            return NULL;
        }
        used += (size_t)got;
    }
    request[*header_size + *body_size] = '\0';
    return request;
}

static void handle_client(int fd, const appnz_cog_config *config) {
    size_t header_size = 0, body_size = 0;
    char *request = read_request(fd, config->max_request_bytes, &header_size, &body_size);
    if (request == NULL) {
        send_json_error(fd, errno == EFBIG ? 413 : 400,
                        errno == EFBIG ? "request body exceeds configured limit" : "invalid HTTP request");
        return;
    }
    if (strncmp(request, "GET /health-check ", 18) == 0) {
        send_text(fd, 200, "application/json",
                  "{\"status\":\"READY\",\"setup\":{\"status\":\"READY\",\"logs\":\"native C runtime ready\"}}");
    } else if (strncmp(request, "GET /healthz ", 13) == 0) {
        send_text(fd, 200, "application/json", "{\"status\":\"ok\"}");
    } else if (strncmp(request, "GET /openapi.json ", 18) == 0) {
        send_text(fd, 200, "application/json", config->schema_json);
    } else if (strncmp(request, "POST /predictions ", 18) == 0) {
        char output_path[4096] = {0};
        char error[1024] = {0};
        const char *mime = "application/octet-stream";
        const char *body = request + header_size;
        if (body_size == 0) {
            send_json_error(fd, 400, "prediction body is required");
        } else if (config->predict(body, output_path, sizeof(output_path),
                                   &mime, error, sizeof(error), config->userdata) != 0) {
            send_json_error(fd, 500, error[0] != '\0' ? error : "prediction failed");
        } else if (send_prediction_file(fd, output_path, mime) != 0) {
            send_json_error(fd, 500, "prediction produced no readable output");
        }
        if (config->remove_output_after_response && output_path[0] != '\0') unlink(output_path);
    } else if (strncmp(request, "GET ", 4) == 0 || strncmp(request, "POST ", 5) == 0) {
        send_json_error(fd, 404, "not found");
    } else {
        send_json_error(fd, 405, "method not allowed");
    }
    free(request);
}

int appnz_cog_serve(const appnz_cog_config *config) {
    int listener, enabled = 1;
    struct sockaddr_in address;
    if (config == NULL || config->predict == NULL || config->schema_json == NULL || config->port == 0) return -1;
    signal(SIGPIPE, SIG_IGN);
    listener = socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0 ||
        setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &enabled, sizeof(enabled)) != 0) {
        perror("socket");
        if (listener >= 0) close(listener);
        return -1;
    }
    memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_port = htons((uint16_t)config->port);
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(listener, (struct sockaddr *)&address, sizeof(address)) != 0 ||
        listen(listener, 16) != 0) {
        perror("server setup");
        close(listener);
        return -1;
    }
    fprintf(stderr, "%s listening on 0.0.0.0:%u\n", config->name, config->port);
    for (;;) {
        int client = accept(listener, NULL, NULL);
        if (client >= 0) {
            handle_client(client, config);
            close(client);
        } else if (errno != EINTR) {
            perror("accept");
        }
    }
}
