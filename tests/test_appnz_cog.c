#define _POSIX_C_SOURCE 200809L

#include "appnz_cog.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(void) {
    const char *json = "{\"input\":{\"video\":\"https:\\/\\/example.com\\/a.mp4\",\"num_levels\":17}}";
    char value[256];
    int levels = 0;
    char path[] = "/tmp/fast-vfx-c-test-XXXXXX";
    char error[128];
    int fd;
    FILE *file;
    unsigned char bytes[3];
    assert(appnz_json_get_string(json, "video", value, sizeof(value)) == 1);
    assert(strcmp(value, "https://example.com/a.mp4") == 0);
    assert(appnz_json_get_int(json, "num_levels", &levels) == 1);
    assert(levels == 17);
    assert(appnz_json_get_int(json, "missing", &levels) == 0);
    fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    assert(appnz_data_uri_to_file("data:application/octet-stream;base64,AAEC", path,
                                  error, sizeof(error)) == 1);
    file = fopen(path, "rb");
    assert(file != NULL);
    assert(fread(bytes, 1, sizeof(bytes), file) == sizeof(bytes));
    assert(bytes[0] == 0 && bytes[1] == 1 && bytes[2] == 2);
    fclose(file);
    unlink(path);
    puts("appnz_cog tests passed");
    return 0;
}
