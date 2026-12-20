#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "appnz_cog.h"
#include "vfx.h"

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char *SCHEMA =
    "{\"inputs\":["
    "{\"name\":\"video\",\"type\":\"video\",\"description\":\"Input video URL or upload\",\"required\":true,\"order\":0},"
    "{\"name\":\"num_levels\",\"type\":\"integer\",\"description\":\"Per-channel banding levels\",\"default\":25,\"required\":false,\"min\":2,\"max\":256,\"order\":1},"
    "{\"name\":\"output_codec\",\"type\":\"string\",\"description\":\"NVIDIA hardware encoder\",\"default\":\"av1_nvenc\",\"required\":false,\"choices\":[\"av1_nvenc\",\"h264_nvenc\"],\"order\":2}"
    "],\"outputKind\":\"video\",\"runtime\":\"cog\"}";

static const char *temp_root(void) {
    return access("/dev/shm", W_OK) == 0 ? "/dev/shm" : "/tmp";
}

static int make_temp(char *path, size_t path_size, const char *label,
                     const char *suffix, char *error, size_t error_size) {
    int descriptor;
    int count = snprintf(path, path_size, "%s/fast-vfx-c-%s-XXXXXX%s",
                         temp_root(), label, suffix);
    if (count < 0 || (size_t)count >= path_size) {
        (void)snprintf(error, error_size, "temporary path is too long");
        return -1;
    }
    descriptor = mkstemps(path, (int)strlen(suffix));
    if (descriptor < 0) {
        (void)snprintf(error, error_size, "cannot create temporary file: %s", strerror(errno));
        return -1;
    }
    close(descriptor);
    return 0;
}

static int predict(const char *request_json, char *output_path,
                   size_t output_path_size, const char **output_mime,
                   char *error, size_t error_size, void *userdata) {
    size_t request_size = strlen(request_json);
    char *video = malloc(request_size + 1);
    char input_path[PATH_MAX] = {0};
    const char *input;
    char codec[32] = "av1_nvenc";
    int levels = 25;
    int local_input_copy = 0;
    vfx_metrics metrics = {0};
    (void)userdata;
    if (video == NULL) {
        (void)snprintf(error, error_size, "out of memory");
        return -1;
    }
    if (!appnz_json_get_string(request_json, "video", video, request_size + 1)) {
        free(video);
        (void)snprintf(error, error_size, "input.video is required");
        return -1;
    }
    (void)appnz_json_get_int(request_json, "num_levels", &levels);
    (void)appnz_json_get_string(request_json, "output_codec", codec, sizeof(codec));
    if (levels < 2 || levels > 256) {
        free(video);
        (void)snprintf(error, error_size, "num_levels must be between 2 and 256");
        return -1;
    }
    if (strcmp(codec, "av1_nvenc") != 0 && strcmp(codec, "h264_nvenc") != 0) {
        free(video);
        (void)snprintf(error, error_size, "output_codec must be av1_nvenc or h264_nvenc");
        return -1;
    }
    input = video;
    if (strncmp(video, "data:", 5) == 0) {
        if (make_temp(input_path, sizeof(input_path), "input", ".bin",
                      error, error_size) != 0) {
            free(video);
            return -1;
        }
        local_input_copy = appnz_data_uri_to_file(video, input_path, error, error_size);
        if (local_input_copy < 0) {
            free(video);
            return -1;
        }
        input = input_path;
    } else if (strncmp(video, "file://", 7) == 0) {
        input = video + 7;
    } else if (strncmp(video, "http://", 7) == 0 || strncmp(video, "https://", 8) == 0) {
        /* A local copy is seekable, which is what lets the video be split
         * across concurrent NVENC sessions. */
        if (make_temp(input_path, sizeof(input_path), "input", ".bin",
                      error, error_size) != 0) {
            free(video);
            return -1;
        }
        if (vfx_fetch_to_file(video, input_path, error, error_size) != 0) {
            unlink(input_path);
            free(video);
            return -1;
        }
        local_input_copy = 1;
        input = input_path;
    }
    if (make_temp(output_path, output_path_size, "output", ".mp4",
                  error, error_size) != 0) {
        if (local_input_copy > 0) unlink(input_path);
        free(video);
        return -1;
    }
    if (vfx_process_video(input, output_path, levels, codec, &metrics,
                          error, error_size) != 0) {
        unlink(output_path);
        output_path[0] = '\0';
        if (local_input_copy > 0) unlink(input_path);
        free(video);
        return -1;
    }
    if (local_input_copy > 0) unlink(input_path);
    fprintf(stderr, "prediction: %lu frames %dx%d in %.3fs (%.1f fps), %s, %d levels, "
            "%d sessions, %d chunks\n",
            metrics.frames, metrics.width, metrics.height, metrics.seconds,
            metrics.seconds > 0.0 ? (double)metrics.frames / metrics.seconds : 0.0,
            codec, levels, metrics.sessions, metrics.chunks);
    *output_mime = "video/mp4";
    free(video);
    return 0;
}

static void usage(const char *program) {
    fprintf(stderr,
            "usage:\n"
            "  %s serve [--port 5000]\n"
            "  %s process INPUT OUTPUT [LEVELS] [av1_nvenc|h264_nvenc]\n"
            "env: FAST_VFX_SESSIONS=N concurrent NVENC sessions (default 3, 1 = sequential)\n",
            program, program);
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "process") == 0) {
        int levels = argc >= 5 ? atoi(argv[4]) : 25;
        const char *codec = argc >= 6 ? argv[5] : "av1_nvenc";
        char error[1024];
        vfx_metrics metrics = {0};
        if (argc < 4) {
            usage(argv[0]);
            return 2;
        }
        if (vfx_process_video(argv[2], argv[3], levels, codec, &metrics,
                              error, sizeof(error)) != 0) {
            fprintf(stderr, "fast-vfx-c: %s\n", error);
            return 1;
        }
        fprintf(stderr, "%lu frames, %dx%d, %.3fs, %.1f fps, %d sessions, %d chunks\n",
                metrics.frames, metrics.width, metrics.height, metrics.seconds,
                metrics.seconds > 0.0 ? (double)metrics.frames / metrics.seconds : 0.0,
                metrics.sessions, metrics.chunks);
        return 0;
    }
    if (argc == 1 || (argc >= 2 && strcmp(argv[1], "serve") == 0)) {
        unsigned port = 5000;
        const char *port_env = getenv("PORT");
        if (port_env != NULL && *port_env != '\0') port = (unsigned)strtoul(port_env, NULL, 10);
        if (argc == 4 && strcmp(argv[2], "--port") == 0)
            port = (unsigned)strtoul(argv[3], NULL, 10);
        if (port < 1 || port > 65535) {
            fprintf(stderr, "invalid port\n");
            return 2;
        }
        appnz_cog_config config = {
            .name = "fast-vfx-c",
            .schema_json = SCHEMA,
            .port = port,
            .max_request_bytes = 256u * 1024u * 1024u,
            .remove_output_after_response = 1,
            .predict = predict,
            .userdata = NULL,
        };
        return appnz_cog_serve(&config) == 0 ? 0 : 1;
    }
    usage(argv[0]);
    return 2;
}
