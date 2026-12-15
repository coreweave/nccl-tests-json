/*************************************************************************
 * Copyright (c) 2016-2025, NVIDIA CORPORATION. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/
// This contains an utlities to handle output both to stdout and to
// json files.
//
// An ad-hoc, libc-based approach to writing json has been adopted to
// keep things simple and to avoid injecting a dependency on the
// library for an external JSON utility.
//
// However, this means that the code is a brittle to changes and care
// should be taken when adding/removing things. Strings are treated as
// UTF-8. Well-formed sequences pass through, malformed bytes become
// U+FFFD, and control characters are escaped.

#include "nccl.h"
#include "nccl_profiler.h"
#include "util.h"
#include "nccl_tests_git_version.h"
#include "os.h"
#include <assert.h>
#include <errno.h>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <string>
#include <sstream>
#include <iomanip>
#include <atomic>
#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <math.h>
#include <dlfcn.h>
#include <nvml.h>
#include <random>

#define PRINT(...) \
  do { \
    if (is_main_thread) printf(__VA_ARGS__); \
  } while (0)

#define MAX_LINE 2048

extern int nThreads;
extern int nGpus;
extern size_t minBytes;
extern size_t maxBytes;
extern size_t stepBytes;
extern size_t stepFactor;
extern int datacheck;
extern int warmup_iters;
extern int iters;
extern int agg_iters;
extern int parallel_init;
extern int blocking_coll;
extern int per_iter_timing;
extern int per_iter_skip;
extern int cudaGraphLaunches;
extern int unalign;
extern int tuning;

static FILE *json_report_fp;
static thread_local bool write_json;

struct groupEvent {
  uint64_t type;
  std::atomic<int> count;
};

struct taskEvent {
  uint64_t type;
  std::atomic<int> count;
  std::atomic<bool> ready;
  union {
    struct {
      const char* implementation;
      const char* algo;
      const char* proto;
      const char* kernelVariant;
      int nChannels;
      uint8_t nWarps;
    } coll;

    struct {
      uint8_t nChannels;
    } p2p;

    struct {
      const char* syncStrategy;
    } ce;
  };
};

struct proxyEvent {
  uint64_t type;
  std::atomic<int> count;
  std::atomic<bool> ready;
  int chunkSize;
};

static struct groupEvent group;
static struct taskEvent task;
static struct proxyEvent proxy;

// This output extends upstream nccl-tests schema version JSON_FILE_VERSION.
// JSON_SCHEMA_VARIANT identifies the revision of the CoreWeave additions
// to it and is bumped independently of upstream.
#define JSON_FILE_VERSION 4
#define JSON_SCHEMA_VARIANT "coreweave-1"

#define TIME_STRING_FORMAT "%Y-%m-%dT%H:%M:%SZ"

typedef enum {
  JSON_NONE, // A pseudo-state meaning that the document is empty
  JSON_KEY,
  JSON_OBJECT_EMPTY,
  JSON_OBJECT_SOME,
  JSON_LIST_EMPTY,
  JSON_LIST_SOME,
} json_state_t;

// We use these statics to maintain a stack of states where we are writing.
// the init_json_output function gets this set up, and it's the finalize_json_output function's job to clean this up.
json_state_t *states = nullptr;
size_t state_cap = 0; // Allocated stack capacity
size_t state_n = 0;   // # of items in the stack.

// Longest input, in bytes, that jsonWriteQuoted consumes from one string.
#define JSON_STRING_MAX_BYTES (2u << 20)

// Return the length of the well-formed UTF-8 sequence starting at 'in',
// or 0 if the bytes at 'in' do not begin one. Single ASCII bytes count
// as a sequence of length 1. The ranges follow the Unicode standard's
// table of well-formed byte sequences, so overlong encodings, surrogate
// code points, and values above U+10FFFF are all rejected.
static int utf8SequenceLength(const unsigned char *in) {
  const unsigned char b0 = in[0];
  if (b0 < 0x80) return 1;
  if (b0 < 0xC2) return 0;

  unsigned char lo = 0x80, hi = 0xBF;
  int len;
  if (b0 <= 0xDF) {
    len = 2;
  }
  else if (b0 <= 0xEF) {
    len = 3;
    if (b0 == 0xE0) lo = 0xA0;
    if (b0 == 0xED) hi = 0x9F;
  }
  else if (b0 <= 0xF4) {
    len = 4;
    if (b0 == 0xF0) lo = 0x90;
    if (b0 == 0xF4) hi = 0x8F;
  }
  else {
    return 0;
  }

  if (in[1] < lo || in[1] > hi) return 0;
  for (int i = 2; i < len; i++) {
    if (in[i] < 0x80 || in[i] > 0xBF) return 0;
  }
  return len;
}

// Write 'in' to json_report_fp as a double-quoted JSON string.
// The input is read as UTF-8. Well-formed sequences are copied through,
// each malformed byte becomes U+FFFD, and control characters are
// escaped. Reading stops after JSON_STRING_MAX_BYTES of input.
static void jsonWriteQuoted(const char *in) {
  const unsigned char *p = (const unsigned char *)in;
  size_t consumed = 0;
  fputc('"', json_report_fp);
  while (*p && consumed < JSON_STRING_MAX_BYTES) {
    const unsigned char c = *p;
    int advance = 1;
    switch (c) {
    case '"':  fputs("\\\"", json_report_fp); break;
    case '\\': fputs("\\\\", json_report_fp); break;
    case '/':  fputs("\\/", json_report_fp); break;
    case '\n': fputs("\\n", json_report_fp); break;
    case '\t': fputs("\\t", json_report_fp); break;
    case '\r': fputs("\\r", json_report_fp); break;
    case '\b': fputs("\\b", json_report_fp); break;
    case '\f': fputs("\\f", json_report_fp); break;
    default:
      if (c < 0x20 || c == 0x7F) {
        fprintf(json_report_fp, "\\u%04x", c);
      }
      else if (c < 0x80) {
        fputc(c, json_report_fp);
      }
      else {
        const int len = utf8SequenceLength(p);
        if (len == 0) {
          fputs("\xEF\xBF\xBD", json_report_fp);
        }
        else {
          fwrite(p, 1, len, json_report_fp);
          advance = len;
        }
      }
      break;
    }
    p += advance;
    consumed += advance;
  }
  fputc('"', json_report_fp);
}

// Push state onto the state stack. Reallocate for extra storage if needed.
// Because JSON_NONE is a pseudo-state, don't allow it to be pushed.
static void jsonPushState(json_state_t state) {
  assert(state != JSON_NONE);
  if(state_cap <= (state_n+1)) {
    state_cap = max((size_t)16, state_cap*2);
    states = (json_state_t *)realloc(states, sizeof(json_state_t)*state_cap);
    assert(states);
  }
  states[state_n++] = state;
}

// Return the current state at the top of the stack
static json_state_t jsonCurrState() {
  if(state_n == 0) {
    return JSON_NONE;
  }
  return states[state_n-1];
}

// Replace the stack with state (equivalent to a pop & push if stack is not empty)
static void jsonReplaceState(json_state_t state) {
  assert(state != JSON_NONE);
  assert(state_n != 0);
  states[state_n-1] = state;
}

// Pop the top state off the stack, or return that the state is empty
static json_state_t jsonPopState() {
  if(state_n == 0) {
    return JSON_NONE;
  }
  return states[--state_n];
}

// Emit a key and separator. Santize the key.
// This is only acceptable if the top state is an object
// Emit a ',' separator of we aren't the first item.
static void jsonKey(const char *name) {
  switch(jsonCurrState()) {
  case JSON_OBJECT_EMPTY:
    jsonReplaceState(JSON_OBJECT_SOME);
    break;
  case JSON_OBJECT_SOME:
    fprintf(json_report_fp, ",");
    break;
  default:
    assert(0);
    break;
  }
  jsonWriteQuoted(name);
  fputc(':', json_report_fp);
  jsonPushState(JSON_KEY);
}

// Helper function for inserting values.
// Only acceptable after keys, top-level, or in lists.
// Emit preceeding ',' if in a list and not first item.
static void jsonValHelper() {
  switch(jsonCurrState()) {
  case JSON_LIST_EMPTY:
    jsonReplaceState(JSON_LIST_SOME);
    break;
  case JSON_LIST_SOME:
    fprintf(json_report_fp, ",");
    break;
  case JSON_KEY:
    jsonPopState();
    break;
  case JSON_NONE:
    break;
  default:
    assert(0);
  }
}

// Start an object
static void jsonStartObject() {
  jsonValHelper();
  fprintf(json_report_fp, "{");
  jsonPushState(JSON_OBJECT_EMPTY);
}

// Close an object
static void jsonFinishObject() {
  switch(jsonPopState()) {
  case JSON_OBJECT_EMPTY:
  case JSON_OBJECT_SOME:
    break;
  default:
    assert(0);
  }
  fprintf(json_report_fp, "}");
}

// Start a list
static void jsonStartList() {
  jsonValHelper();
  fprintf(json_report_fp, "[");
  jsonPushState(JSON_LIST_EMPTY);
}

// Close a list
static void jsonFinishList() {
  switch(jsonPopState()) {
  case JSON_LIST_EMPTY:
  case JSON_LIST_SOME:
    break;
  default:
    assert(0);
  }
  fprintf(json_report_fp, "]");
}

// Write a null value
static void jsonNull() {
  jsonValHelper();
  fprintf(json_report_fp, "null");
}

static void jsonFinishCurrent() {
  switch(jsonCurrState()) {
  case JSON_KEY:
    jsonNull();
    break;
  case JSON_OBJECT_EMPTY:
  case JSON_OBJECT_SOME:
    jsonFinishObject();
    break;
  case JSON_LIST_EMPTY:
  case JSON_LIST_SOME:
    jsonFinishList();
    break;
  default:
    assert(0);
  }
}

// Write a (sanititzed) string
static void jsonStr(const char *str) {
  if(str == nullptr) {
    jsonNull();
    return;
  }
  jsonValHelper();
  jsonWriteQuoted(str);
}

// Write a bool as "true" or "false" strings.
static void jsonBool(bool val) {
  jsonStr(val ? "true" : "false");
}

// Write an integer value
static void jsonInt(const int val) {
  jsonValHelper();
  fprintf(json_report_fp, "%d", val);
}

// Write a size_t value
static void jsonSize_t(const size_t val) {
  jsonValHelper();
  fprintf(json_report_fp, "%zu", val);
}

// Write a double value
static void jsonDouble(const double val) {
  jsonValHelper();
  if(val != val) {
    fprintf(json_report_fp, "\"nan\"");
  }
  else if(isinf(val)) {
    // JSON has no infinity literal, so this is a string like the "nan" case above.
    fprintf(json_report_fp, val < 0 ? "\"-inf\"" : "\"inf\"");
  }
  else {
    fprintf(json_report_fp, "%lf", val);
  }
}

// Fill buff with a formatted time string corresponding to 'now.
// Write len or fewer bytes.
void formatNow(char *buff, int len) {
  time_t now;
  time(&now);
  struct tm *timeinfo = gmtime(&now);

  strftime(buff, len, TIME_STRING_FORMAT, timeinfo);
}

// Only variables whose names start with one of these prefixes, or equal one
// of the names that follow, reach the env array. The rest of the environment
// has no bearing on NCCL performance. All name tables in this section are
// compared without regard to case.
static const char *const RELEVANT_ENV_NAME_PREFIXES[] = {
  "NCCL_", "UCX_", "UCC_", "HCOLL_", "SHARP_", "OMPI_", "OPAL_", "PRTE_",
  "PMIX_", "PMI_", "MPICH_", "I_MPI_", "SLURM_", "SLURMD_", "CUDA_",
  "NVIDIA_", "NV_", "GDRCOPY_", "MLX5_", "RDMAV_", "IBV_",
};
static const char *const RELEVANT_ENV_NAMES[] = {
  "LD_LIBRARY_PATH", "LD_PRELOAD",
};

// Variables that pass the tables above but carry a username rather than a
// setting.
static const char *const DENIED_ENV_NAMES[] = {
  "SLURM_JOB_USER",
};

// Names containing any of these mark variables that hold credentials or
// deployment details, such as a hand-rolled SLURM_API_KEY. They are left
// out of the env array unless the name also contains one of
// EXEMPT_ENV_NAME_PARTS.
static const char *const SENSITIVE_ENV_NAME_PARTS[] = {
  "KEY", "TOKEN", "SECRET", "PASS", "PWD", "CRED", "AUTH", "PRIVATE",
  "SIGNING", "SIGNATURE", "HMAC", "SALT", "JWT", "BEARER", "COOKIE",
  "SESSION", "LICENSE", "LICENCE", "DSN", "URL", "DATABASE", "REDIS",
  "MONGODB", "CONNECTION_STRING", "USERNAME", "EMAIL",
};

// InfiniBand partition keys such as NCCL_IB_PKEY and UCX_IB_PKEY are
// settings, not secrets, and stay in despite matching KEY above.
static const char *const EXEMPT_ENV_NAME_PARTS[] = {
  "PKEY",
};

// Values that begin with any of these, compared exactly, are credentials
// issued by a known service. The variable stays in the env array with its
// value replaced by ENV_REDACTED_VALUE.
static const char *const SECRET_VALUE_PREFIXES[] = {
  "sk-", "sk_", "rk_",                              // OpenAI, Anthropic, Stripe
  "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_",
  "glpat-",                                         // GitLab
  "xox", "xapp-",                                   // Slack
  "AKIA", "ASIA",                                   // AWS access key ids
  "AIza", "ya29.",                                  // Google API key, OAuth token
  "hf_", "npm_", "pypi-", "dop_v1_", "SG.",
  "eyJ",                                            // base64 JSON, as in a JWT
  "-----BEGIN",                                     // PEM block
  "Bearer ",
};

static const char ENV_REDACTED_VALUE[] = "<redacted>";

// The three matchers below compare the variable name in [name, nameEnd)
// against a table without regard to case.
template <size_t N>
static bool envNameStartsWith(const char *name, const char *nameEnd, const char *const (&prefixes)[N]) {
  const size_t nameLen = nameEnd - name;
  for (const char *prefix : prefixes) {
    const size_t prefixLen = strlen(prefix);
    if (prefixLen <= nameLen && strncasecmp(name, prefix, prefixLen) == 0) return true;
  }
  return false;
}

template <size_t N>
static bool envNameEquals(const char *name, const char *nameEnd, const char *const (&wholes)[N]) {
  const size_t nameLen = nameEnd - name;
  for (const char *whole : wholes) {
    if (strlen(whole) == nameLen && strncasecmp(name, whole, nameLen) == 0) return true;
  }
  return false;
}

template <size_t N>
static bool envNameContains(const char *name, const char *nameEnd, const char *const (&parts)[N]) {
  const size_t nameLen = nameEnd - name;
  for (const char *part : parts) {
    const size_t partLen = strlen(part);
    for (size_t i = 0; i + partLen <= nameLen; i++) {
      if (strncasecmp(name + i, part, partLen) == 0) return true;
    }
  }
  return false;
}

// Return true when 'value' starts with one of SECRET_VALUE_PREFIXES.
static bool envValueLooksSecret(const char *value) {
  for (const char *prefix : SECRET_VALUE_PREFIXES) {
    if (strncmp(value, prefix, strlen(prefix)) == 0) return true;
  }
  return false;
}

enum envVerdict_t { ENV_OMIT, ENV_KEEP, ENV_REDACT };

// Decide whether to omit, keep, or redact one KEY=VALUE environment entry,
// according to the tables above. When the answer is ENV_REDACT, this also
// stores the length of KEY in 'nameLen', so the caller can write KEY back
// out with the redacted value.
static envVerdict_t classifyEnvEntry(const char *entry, size_t *nameLen) {
  const char *eq = strchr(entry, '=');
  const char *nameEnd = eq ? eq : entry + strlen(entry);
  if (!envNameStartsWith(entry, nameEnd, RELEVANT_ENV_NAME_PREFIXES)
      && !envNameEquals(entry, nameEnd, RELEVANT_ENV_NAMES)) return ENV_OMIT;
  if (envNameEquals(entry, nameEnd, DENIED_ENV_NAMES)) return ENV_OMIT;
  if (envNameContains(entry, nameEnd, SENSITIVE_ENV_NAME_PARTS)
      && !envNameContains(entry, nameEnd, EXEMPT_ENV_NAME_PARTS)) return ENV_OMIT;
  if (eq && envValueLooksSecret(eq + 1)) {
    *nameLen = eq - entry;
    return ENV_REDACT;
  }
  return ENV_KEEP;
}

char **reportableEnv(char **envp) {
  size_t kept = 0, redactedBytes = 0, nameLen;
  for (char **e = envp; *e; e++) {
    switch (classifyEnvEntry(*e, &nameLen)) {
      case ENV_OMIT: break;
      case ENV_KEEP: kept++; break;
      case ENV_REDACT: kept++; redactedBytes += nameLen + 1 + sizeof(ENV_REDACTED_VALUE); break;
    }
  }
  char **out = (char **)malloc((kept + 1) * sizeof(char *) + redactedBytes);
  if (out == nullptr) return nullptr;
  char *redacted = (char *)(out + kept + 1);
  size_t i = 0;
  for (char **e = envp; *e; e++) {
    switch (classifyEnvEntry(*e, &nameLen)) {
      case ENV_OMIT: break;
      case ENV_KEEP: out[i++] = *e; break;
      case ENV_REDACT:
        out[i++] = redacted;
        redacted += sprintf(redacted, "%.*s=%s", (int)nameLen, *e, ENV_REDACTED_VALUE) + 1;
        break;
    }
  }
  out[i] = nullptr;
  return out;
}

// We provide some status line to stdout.
// The JSON stream is left with a trailing comma and the top-level
// object open for the next set of top-level items (config and
// results).

// This uses unguarded 'printf' rather than the PRINT() macro because
// is_main_thread is not set up at this point.
void jsonOutputInit(const char *in_path,
                    int argc, char **argv,
                    char **envp) {
  if(in_path == nullptr) {
    return;
  }

  #ifdef MPI_SUPPORT
  int proc;
  MPI_Comm_rank(MPI_COMM_WORLD, &proc);
  if(proc != 0) {
    return;
  }
  #endif

  char *try_path = strdup(in_path);
  int try_count = 0;
  json_report_fp = fopen(try_path, "wx");
  while(json_report_fp == NULL) {
    if(errno != EEXIST) {
      printf("# skipping json output; %s not accessible\n", try_path);
      free(try_path);
      return;
    }
    free(try_path);
    if(ncclTestAsprintf(&try_path, "%s.%d", in_path, try_count++) == -1) {
      printf("# skipping json output; failed to probe destination\n");
      return;
    }
    json_report_fp = fopen(try_path, "wx");
  }

  printf("# Writing JSON output to %s\n", try_path);
  free(try_path);

  write_json = true;

  jsonStartObject(); // will be closed finalize_json_output

  jsonKey("version"); jsonInt(JSON_FILE_VERSION);
  jsonKey("schema_variant"); jsonStr(JSON_SCHEMA_VARIANT);

  jsonKey("start_time");
  {
    char timebuffer[128];
    formatNow(timebuffer, sizeof(timebuffer));
    jsonStr(timebuffer);
  }

  jsonKey("args");
  jsonStartList();
  for(int i = 0; i < argc; i++) {
    jsonStr(argv[i]);
  }
  jsonFinishList();

  jsonKey("env");
  jsonStartList();
  for(char **e = envp; *e; e++) {
    size_t nameLen;
    switch (classifyEnvEntry(*e, &nameLen)) {
      case ENV_OMIT: break;
      case ENV_KEEP: jsonStr(*e); break;
      case ENV_REDACT: {
        char *redacted = nullptr;
        if (asprintf(&redacted, "%.*s=%s", (int)nameLen, *e, ENV_REDACTED_VALUE) != -1) {
          jsonStr(redacted);
          free(redacted);
        }
        break;
      }
    }
  }
  jsonFinishList();
  jsonKey("nccl_version"); jsonInt(test_ncclVersion);
}

void jsonIdentifyWriter(bool is_writer) {
  write_json &= is_writer;
}

// This cleans up the json output, finishing the object and closing the file.
// If we were not writing json output, we don't do anything.
void jsonOutputFinalize() {
  if(write_json) {

    // Close any containers left open by an early exit so end_time lands
    // in the root object, which jsonOutputInit opened.
    while(state_n > 1) {
      jsonFinishCurrent();
    }

    jsonKey("end_time");
    char timebuffer[128];
    formatNow(timebuffer, sizeof(timebuffer));
    jsonStr(timebuffer);

    jsonFinishObject();

    assert(jsonCurrState() == JSON_NONE);
    free(states);
    states = nullptr;
    state_n = 0;
    state_cap = 0;

    fclose(json_report_fp);
    json_report_fp = nullptr;
  }
}

struct rankInfo_t {
  int rank;
  int group;
  int pid;
  char hostname[1024];
  int device;
  char device_hex[128];
  char devinfo[1024];
  char gpuSerial[NVML_DEVICE_SERIAL_BUFFER_SIZE];
};

// Serial printed on stdout for a GPU whose serial could not be read.
// jsonRankInfo turns it back into a JSON null.
static const char UNKNOWN_SERIAL[] = "unknown";

// Parse the "# Rank" line at the start of 'instring' into 'rank' and return
// the number of bytes consumed, or 0 when no complete record starts there.
// A process writes one such line for each of its GPUs, so callers advance by
// the returned count and parse again until 0.
// The sscanf format below stores at most 29 characters plus a NUL into
// gpuSerial, whose size comes from NVML_DEVICE_SERIAL_BUFFER_SIZE.
static_assert(sizeof(rankInfo_t::gpuSerial) == 30,
              "parseRankInfo assumes that rankInfo_t::gpuSerial has a width of 30 bytes.");
static int parseRankInfo(rankInfo_t *rank, const char *instring) {
  int end = 0;
  const int matched = sscanf(instring,
         "#  Rank %d Group %d Pid %d on %1023s device %d [%127[^]]] %1023[^#]#%29[^\n]\n%n",
         &rank->rank,
         &rank->group,
         &rank->pid,
         rank->hostname,
         &rank->device,
         rank->device_hex,
         rank->devinfo,
         rank->gpuSerial,
         &end);
  // A record is complete only when all 8 fields matched. A serial containing
  // a '.' is the "...\n" marker that writeDeviceReport writes over the tail of
  // a full buffer, and a record carrying it is rejected as well. Returning 0
  // ends the caller's loop.
  if (matched != 8 || strchr(rank->gpuSerial, '.') != nullptr) {
    return 0;
  }
  return end;
}

static void jsonRankInfo(const rankInfo_t *ri) {
  jsonStartObject();
  jsonKey("rank");        jsonInt(ri->rank);
  jsonKey("group");       jsonInt(ri->group);
  jsonKey("pid");         jsonInt(ri->pid);
  jsonKey("hostname");    jsonStr(ri->hostname);
  jsonKey("device");      jsonInt(ri->device);
  jsonKey("device_hex");  jsonStr(ri->device_hex);
  jsonKey("device_info"); jsonStr(ri->devinfo);
  jsonKey("serial");
  if (strcmp(ri->gpuSerial, UNKNOWN_SERIAL) == 0) {
    jsonNull();
  }
  else {
    jsonStr(ri->gpuSerial);
  }
  jsonFinishObject();
}

#ifdef NCCL_TESTS_EXTENSION
#include <ctype.h>
#include <dirent.h>
#include <sched.h>
#include <unistd.h>
#ifndef NVML_DEVICE_UUID_V2_BUFFER_SIZE
#define NVML_DEVICE_UUID_V2_BUFFER_SIZE 96
#endif
#ifndef NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE
#define NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE 32
#endif
#define EXT_FIELD_LEN 512
// One process's extension records: the process record (up to about 1.6 KB) and one device
// record per local GPU (up to about 140 bytes each).
#define EXT_LINE 4096

// NUMA node of the PCI device from sysfs, or -1 when the kernel does not report one.
static int getPciNumaNode(const char *pciBusId) {
    char lower[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE];
    size_t n = 0;
    for (; pciBusId[n] != '\0' && n + 1 < sizeof(lower); n++) lower[n] = (char)tolower((unsigned char)pciBusId[n]);
    lower[n] = '\0';
    // NVML and CUDA use an 8-digit domain, sysfs a 4-digit one.
    const char *id = (n > 12 && strncmp(lower, "0000", 4) == 0) ? lower + 4 : lower;
    char path[128];
    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/numa_node", id);
    FILE *f = fopen(path, "r");
    int node = -1;
    if (f != nullptr) {
        if (fscanf(f, "%d", &node) != 1) node = -1;
        fclose(f);
    }
    return node;
}

// Writes the CPUs in set as a compact list such as "0-71,144-215". A list that does not fit
// whole is written as "unknown", so a cut-off CPU number is never reported.
static void cpuSetToList(const cpu_set_t *set, char *out, size_t len) {
    size_t used = 0;
    out[0] = '\0';
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, set)) continue;
        int last = cpu;
        while (last + 1 < CPU_SETSIZE && CPU_ISSET(last + 1, set)) last++;
        int w = (last == cpu) ? snprintf(out + used, len - used, "%s%d", used ? "," : "", cpu)
                              : snprintf(out + used, len - used, "%s%d-%d", used ? "," : "", cpu, last);
        if (w < 0 || (size_t)w >= len - used) { snprintf(out, len, "unknown"); return; }
        used += (size_t)w;
        cpu = last;
    }
    if (out[0] == '\0') snprintf(out, len, "unknown");
}

// True when a CPU of the mask is in the kernel's CPU list for the NUMA node.
static bool nodeOverlapsMask(int node, const cpu_set_t *mask) {
    char path[96];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE *f = fopen(path, "r");
    if (f == nullptr) return false;
    char list[4096] = {0};
    bool overlap = false;
    if (fgets(list, sizeof(list), f) != nullptr) {
        char *save = nullptr;
        for (char *tok = strtok_r(list, ",\n", &save); tok && !overlap; tok = strtok_r(nullptr, ",\n", &save)) {
            int a = -1, b = -1;
            int got = sscanf(tok, "%d-%d", &a, &b);
            if (got == 1) b = a;
            for (int c = a; got >= 1 && c >= 0 && c <= b && c < CPU_SETSIZE; c++) if (CPU_ISSET(c, mask)) { overlap = true; break; }
        }
    }
    fclose(f);
    return overlap;
}

// CPU affinity of this process and the NUMA nodes those CPUs belong to.
static void getProcessPlacement(char *cpus, size_t cpusLen, char *nodes, size_t nodesLen) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        snprintf(cpus, cpusLen, "unknown");
        snprintf(nodes, nodesLen, "unknown");
        return;
    }
    cpuSetToList(&mask, cpus, cpusLen);
    // The kernel lists the NUMA nodes that exist, such as "0-1", and only those are checked.
    // Without that list every possible node number is tried.
    char online[4096] = {0};
    FILE *f = fopen("/sys/devices/system/node/online", "r");
    bool haveOnline = f != nullptr && fgets(online, sizeof(online), f) != nullptr
                      && online[0] != '\0' && online[0] != '\n';
    if (f != nullptr) fclose(f);
    if (!haveOnline) snprintf(online, sizeof(online), "0-1023");
    size_t used = 0;
    nodes[0] = '\0';
    char *save = nullptr;
    for (char *tok = strtok_r(online, ",\n", &save); tok; tok = strtok_r(nullptr, ",\n", &save)) {
        int a = -1, b = -1;
        int got = sscanf(tok, "%d-%d", &a, &b);
        if (got == 1) b = a;
        for (int node = a; got >= 1 && node >= 0 && node <= b && node < 1024; node++) {
            if (!nodeOverlapsMask(node, &mask)) continue;
            int w = snprintf(nodes + used, nodesLen - used, "%s%d", used ? "," : "", node);
            // A list that does not fit whole is written as "unknown", never cut off.
            if (w < 0 || (size_t)w >= nodesLen - used) { snprintf(nodes, nodesLen, "unknown"); return; }
            used += (size_t)w;
        }
    }
    if (nodes[0] == '\0') snprintf(nodes, nodesLen, "unknown");
}

// Extension-only facts gathered with each process's device records. One "P" entry carries the
// process placement and the extension's own local text, then one "D" entry per local GPU.
struct ExtDeviceInfo {
    char uuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE];
    char vbios[NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE];
    int numaNode;
};
struct ExtProcessInfo {
    char cpus[EXT_FIELD_LEN];
    char cpuNodes[64];
    char local[EXT_FIELD_LEN * 2];
};

static void extParseProcess(const char *entries, ExtProcessInfo *out) {
    snprintf(out->cpus, sizeof(out->cpus), "unknown");
    snprintf(out->cpuNodes, sizeof(out->cpuNodes), "unknown");
    out->local[0] = '\0';
    if (entries == nullptr || strncmp(entries, "P ", 2) != 0) return;
    char cpus[EXT_FIELD_LEN], nodes[64];
    int consumed = 0;
    // Stop right after the node token. A space before %n would also consume the newline of
    // an empty local text, and the first device record would be read as that text.
    if (sscanf(entries, "P %511s %63s%n", cpus, nodes, &consumed) < 2) return;
    snprintf(out->cpus, sizeof(out->cpus), "%s", cpus);
    snprintf(out->cpuNodes, sizeof(out->cpuNodes), "%s", nodes);
    const char *rest = entries + consumed;
    if (*rest == ' ') rest++;
    size_t n = strcspn(rest, "\n");
    if (n >= sizeof(out->local)) n = sizeof(out->local) - 1;
    memcpy(out->local, rest, n);
    out->local[n] = '\0';
}

// Finds the "D" entry for cudaDev. Missing values read "unknown" and -1.
static void extLookupDevice(const char *entries, int cudaDev, ExtDeviceInfo *out) {
    snprintf(out->uuid, sizeof(out->uuid), "unknown");
    snprintf(out->vbios, sizeof(out->vbios), "unknown");
    out->numaNode = -1;
    const char *cursor = entries;
    while (cursor != nullptr && *cursor != '\0') {
        const char *eol = strchr(cursor, '\n');
        int dev = -1, node = -1;
        char uuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE], vbios[NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE];
        if (cursor[0] == 'D' && sscanf(cursor, "D %d %95s %31s %d", &dev, uuid, vbios, &node) == 4 && dev == cudaDev) {
            snprintf(out->uuid, sizeof(out->uuid), "%s", uuid);
            snprintf(out->vbios, sizeof(out->vbios), "%s", vbios);
            out->numaNode = node;
            return;
        }
        if (eol == nullptr) break;
        cursor = eol + 1;
    }
}
#endif

// NVML loaded from the driver's libnvidia-ml.so.1 at runtime. 'ready' is
// true only when the library and every needed symbol resolved and
// nvmlInit succeeded. The destructor shuts NVML down and unloads the
// library on every exit path from the owning scope.
struct NvmlSession {
  typedef nvmlReturn_t (*InitFn)();
  typedef nvmlReturn_t (*ShutdownFn)();
  typedef nvmlReturn_t (*GetHandleByPciBusIdFn)(const char *, nvmlDevice_t *);
  typedef nvmlReturn_t (*GetSerialFn)(nvmlDevice_t, char *, unsigned int);
  typedef const char *(*ErrorStringFn)(nvmlReturn_t);

  void *lib = nullptr;
  InitFn init = nullptr;
  ShutdownFn shutdown = nullptr;
  GetHandleByPciBusIdFn getHandleByPciBusId = nullptr;
  GetSerialFn getSerial = nullptr;
  ErrorStringFn errorString = nullptr;
#ifdef NCCL_TESTS_EXTENSION
  // The extension reads each GPU's UUID and VBIOS version through these.
  // The constructor treats them as optional, so GPU serials still work with
  // a driver that lacks them.
  typedef nvmlReturn_t (*GetStringFn)(nvmlDevice_t, char *, unsigned int);
  GetStringFn getUuid = nullptr;
  GetStringFn getVbiosVersion = nullptr;
#endif
  bool ready = false;

  NvmlSession() {
    lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    if (lib == nullptr) return;
    init = (InitFn)dlsym(lib, "nvmlInit_v2");
    shutdown = (ShutdownFn)dlsym(lib, "nvmlShutdown");
    getHandleByPciBusId = (GetHandleByPciBusIdFn)dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2");
    getSerial = (GetSerialFn)dlsym(lib, "nvmlDeviceGetSerial");
    errorString = (ErrorStringFn)dlsym(lib, "nvmlErrorString");
#ifdef NCCL_TESTS_EXTENSION
    getUuid = (GetStringFn)dlsym(lib, "nvmlDeviceGetUUID");
    getVbiosVersion = (GetStringFn)dlsym(lib, "nvmlDeviceGetVbiosVersion");
#endif
    if (!init || !shutdown || !getHandleByPciBusId || !getSerial || !errorString) return;
    ready = (init() == NVML_SUCCESS);
  }

  ~NvmlSession() {
    if (ready && shutdown() != NVML_SUCCESS) {
      fprintf(stderr, "Failed to shut down NVML.\n");
    }
    if (lib != nullptr) {
      dlclose(lib);
    }
  }

  NvmlSession(const NvmlSession&) = delete;
  NvmlSession& operator=(const NvmlSession&) = delete;
};

// Fetch the serial number for the GPU at 'pciBusId' into 'serial', which
// must hold NVML_DEVICE_SERIAL_BUFFER_SIZE bytes. 'nvml' must be ready.
// Returns 0 on success and nonzero when the handle or serial lookup
// fails or the serial comes back empty.
static int getGPUSerial(const NvmlSession &nvml, const char *pciBusId, char *serial) {
  nvmlDevice_t device;

  // The PCI bus id identifies the physical device, while CUDA ordinals are
  // remapped by CUDA_VISIBLE_DEVICES and do not line up with NVML indices.
  nvmlReturn_t result = nvml.getHandleByPciBusId(pciBusId, &device);
  if (NVML_SUCCESS != result) {
    fprintf(stderr, "Failed to get device handle for PCI %s: %s\n", pciBusId, nvml.errorString(result));
    return 1;
  }

  result = nvml.getSerial(device, serial, NVML_DEVICE_SERIAL_BUFFER_SIZE);
  if (NVML_SUCCESS != result) {
    fprintf(stderr, "Failed to get serial number for PCI %s: %s\n", pciBusId, nvml.errorString(result));
    return 1;
  }
  if (serial[0] == '\0') {
    fprintf(stderr, "Failed to get serial number for PCI %s: empty serial\n", pciBusId);
    return 1;
  }

  return 0;
}

#ifdef NCCL_TESTS_EXTENSION
// Per-GPU identity for the built-in extension only. The NVML serial is shared by the GPUs of
// one module on some boards, so the extension also gets the device UUID. The UUIDs travel in
// their own gathered buffer, one "device uuid" entry per local GPU, so the printed device
// lines and the JSON stay identical to a stock build.
//
// Read one string property of the GPU at "pciBusId" into "out" through
// "get", which is nvml.getUuid or nvml.getVbiosVersion. Returns nonzero
// when "get" is unavailable, the lookup fails, or the string is empty.
static int getGPUString(const NvmlSession &nvml, NvmlSession::GetStringFn get,
                        const char *pciBusId, char *out, size_t len) {
  nvmlDevice_t device;
  if (get == nullptr) return 1;
  if (nvml.getHandleByPciBusId(pciBusId, &device) != NVML_SUCCESS) return 1;
  if (get(device, out, (unsigned int)len) != NVML_SUCCESS) return 1;
  return out[0] == '\0';
}
#endif

// Write a random RFC 4122 version 4 UUID into 'out' as 36 characters plus NUL.
static void genUuidV4(char out[37]) {
  std::random_device rd;
  unsigned char b[16];
  for (int i = 0; i < 16; i += 4) {
    unsigned int r = rd();
    b[i+0] =  r        & 0xFF;
    b[i+1] = (r >> 8)  & 0xFF;
    b[i+2] = (r >> 16) & 0xFF;
    b[i+3] = (r >> 24) & 0xFF;
  }
  b[6] = (b[6] & 0x0F) | 0x40;  // version 4
  b[8] = (b[8] & 0x3F) | 0x80;  // variant 10x
  snprintf(out, 37,
      "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
      b[0],b[1],b[2],b[3],b[4],b[5],b[6],b[7],b[8],b[9],b[10],b[11],b[12],b[13],b[14],b[15]);
}

// Write the start of a benchmark output line containing the bytes &
// op type, both to stdout and to json if we are writing there.
void writeBenchmarkLinePreamble(size_t nBytes, size_t nElem, const char typeName[], const char opName[], int root) {
  char rootName[100];
  sprintf(rootName, "%6i", root);
  PRINT("%12li  %12li  %8s  %6s  %6s", nBytes, nElem, typeName, opName, rootName);
  NCCL_TESTS_EXT(nccl_tests_ext_size_begin(nBytes, nElem, typeName, opName, root));

  if(write_json) {
    jsonStartObject();
    jsonKey("size");  jsonSize_t(nBytes);
    jsonKey("count"); jsonSize_t(nElem);
    jsonKey("type");  jsonStr(typeName);
    jsonKey("redop"); jsonStr(opName);
    jsonKey("root");  jsonStr(rootName);
  }
}

// Finish a result record we were writing to stdout/json
void writeBenchmarkLineTerminator(int actualIters, const char *name) {
  const bool taskReady = task.ready.load(std::memory_order_acquire);
  const bool proxyReady = proxy.ready.load(std::memory_order_acquire);
  const char* implementation = "N/A";
  const char* algo = "N/A";
  const char* proto = "N/A";
  const char* kernelVariant = "N/A";
  const char* syncStrategy = "N/A";
  int nChannels = -1;
  int nWarps = -1;

  if (taskReady) {
    if (task.type == ncclProfileColl) {
      implementation = task.coll.implementation;
      algo = task.coll.algo;
      proto = task.coll.proto;
      kernelVariant = task.coll.kernelVariant;
      nChannels = task.coll.nChannels;
      nWarps = task.coll.nWarps;
    } else if (task.type == ncclProfileP2p) {
      implementation = "P2P";
      nChannels = task.p2p.nChannels;
    } else if (task.type == ncclProfileCeColl) {
      implementation = "CE";
      syncStrategy = task.ce.syncStrategy;
    }
  }

  if (tuning) {
    PRINT("  %-4s  %-14s  %-8s  %-18s  %-8s", implementation, algo, proto, kernelVariant, syncStrategy);
    if (nChannels >= 0) PRINT("  %-9d", nChannels);
    else PRINT("  %-9s", "N/A");
    if (nWarps >= 0) PRINT("  %-6d", nWarps);
    else PRINT("  %-6s", "N/A");
    if (proxyReady) PRINT("  %-12d", proxy.chunkSize);
    else PRINT("  %-12s", "N/A");
  }
  PRINT("\n");
  if(write_json) {
    if (tuning) {
      jsonKey("tuning"); jsonStartObject();
      jsonKey("implementation"); jsonStr(implementation);
      jsonKey("algo"); jsonStr(algo);
      jsonKey("proto"); jsonStr(proto);
      jsonKey("kernelVariant"); jsonStr(kernelVariant);
      jsonKey("syncStrategy"); jsonStr(syncStrategy);
      jsonKey("#channels"); nChannels >= 0 ? jsonInt(nChannels) : jsonStr("N/A");
      jsonKey("#warps"); nWarps >= 0 ? jsonInt(nWarps) : jsonStr("N/A");
      jsonKey("netChunkSize"); proxyReady ? jsonInt(proxy.chunkSize) : jsonStr("N/A");
      jsonFinishObject();
    }
    jsonKey("actual_iterations"); jsonInt(actualIters);
    jsonKey("experiment_name");   jsonStr(name);
    jsonFinishObject();
  }
  task.ready.store(false, std::memory_order_relaxed);
  proxy.ready.store(false, std::memory_order_relaxed);
}

// Handle a cases where we don't write out of place results
void writeBenchMarkLineNullBody() {
  PRINT("                                ");  // only do in-place for trace replay
  if(write_json) {
    jsonKey("out_of_place"); jsonNull();
  }
}

void getFloatStr(double value, int width, char* str) {
  if (snprintf(str, width+1, "%*.2f", width, value) <= width) return;
  if (snprintf(str, width+1, "%*.1f", width, value) <= width) return;
  if (snprintf(str, width+1, "%*.0f", width, value) <= width) return;
  snprintf(str, width+1, width >= 7 ? "%*.1e" : "%*.0e", width, value);
}

// Write the performance-related payload to stdout/json.
// We call this function twice at the top level per test: once for out-of-place, and once for in-place.
// The Json output assumes out-of-place happens first.
void writeBenchmarkLineBody(double timeUsec, double algBw, double busBw, bool reportErrors, int64_t wrongElts, bool report_cputime, bool report_timestamps, bool out_of_place) {
  char timeStr[8];
  getFloatStr(timeUsec, 7, timeStr);

  char algBwStr[7];
  getFloatStr(algBw, 6, algBwStr);

  char busBwStr[7];
  getFloatStr(busBw, 6, busBwStr);

  if (reportErrors) {
    PRINT("  %7s  %6s  %6s  %6g", timeStr, algBwStr, busBwStr, (double)wrongElts);
  } else {
    PRINT("  %7s  %6s  %6s    N/A", timeStr, algBwStr, busBwStr);
  }

  if (!out_of_place && report_timestamps && !per_iter_timing) writeTimestamp();

  NCCL_TESTS_EXT(nccl_tests_ext_size_result(out_of_place, timeUsec, algBw, busBw, reportErrors, (long long)wrongElts, report_cputime ? 1 : 0));

  if(write_json) {
    jsonKey(out_of_place ? "out_of_place" : "in_place");
    jsonStartObject();
    jsonKey(report_cputime ? "cpu_time" : "time"); jsonDouble(timeUsec);
    jsonKey("alg_bw");                             jsonDouble(algBw);
    jsonKey("bus_bw");                             jsonDouble(busBw);
    jsonKey("nwrong");                             (reportErrors ? jsonDouble((double)wrongElts) : jsonNull());
    jsonFinishObject();
  }
}

static int cmpDouble(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da > db) - (da < db);
}

static int percentileIndex(int n, int percentile) {
  return std::min(n - 1, (n * percentile + 99) / 100 - 1);
}

void computeIterStats(const double* times, int n, struct IterStats* stats) {
  double* sorted = (double*)malloc(n * sizeof(double));
  memcpy(sorted, times, n * sizeof(double));
  qsort(sorted, n, sizeof(double), cmpDouble);

  stats->min = sorted[0];
  stats->max = sorted[n - 1];
  stats->p50 = sorted[n / 2];
  stats->p95 = sorted[percentileIndex(n, 95)];
  stats->p99 = sorted[percentileIndex(n, 99)];

  double sum = 0;
  for (int i = 0; i < n; i++) sum += sorted[i];
  stats->avg = sum / n;

  double var = 0;
  for (int i = 0; i < n; i++) {
    double d = sorted[i] - stats->avg;
    var += d * d;
  }
  stats->stdev = sqrt(var / n);
  free(sorted);
}

void writePerIterReport(const struct IterStats* stats, const double* iterTimes, int nIters, int skippedIters, bool out_of_place, const double* allProcessTimes, int nProcs) {
  double cvPct = stats->avg > 0 ? (stats->stdev / stats->avg) * 100.0 : 0.0;

  char minStr[8], maxStr[8], p99Str[8], cvStr[8];
  getFloatStr(stats->min * 1e6, 7, minStr);
  getFloatStr(stats->max * 1e6, 7, maxStr);
  getFloatStr(stats->p99 * 1e6, 7, p99Str);
  getFloatStr(cvPct, 7, cvStr);

  PRINT("  %7s  %7s  %7s  %7s", minStr, maxStr, p99Str, cvStr);

  if (write_json) {
    const char* key = out_of_place ? "out_of_place_per_iter" : "in_place_per_iter";
    jsonKey(key);
    jsonStartObject();
    jsonKey("skipped_iterations"); jsonInt(skippedIters);
    jsonKey("min_us");   jsonDouble(stats->min * 1e6);
    jsonKey("max_us");   jsonDouble(stats->max * 1e6);
    jsonKey("avg_us");   jsonDouble(stats->avg * 1e6);
    jsonKey("p50_us");   jsonDouble(stats->p50 * 1e6);
    jsonKey("p95_us");   jsonDouble(stats->p95 * 1e6);
    jsonKey("p99_us");   jsonDouble(stats->p99 * 1e6);
    jsonKey("stdev_us"); jsonDouble(stats->stdev * 1e6);
    jsonKey("cv_pct");   jsonDouble(cvPct);
    jsonKey("times_us"); jsonStartList();
    for (int i = 0; i < nIters; i++) {
      jsonDouble(iterTimes[i] * 1e6);
    }
    jsonFinishList();

    if (allProcessTimes && nProcs > 1) {
      jsonKey("per_process_max_times_us");
      jsonStartList();
      for (int r = 0; r < nProcs; r++) {
        jsonStartList();
        for (int i = 0; i < nIters; i++) {
          jsonDouble(allProcessTimes[r * nIters + i] * 1e6);
        }
        jsonFinishList();
      }
      jsonFinishList();
    }

    jsonFinishObject();
  }
}

void writeTimestamp() {
  char timebuffer[128];
  formatNow(timebuffer, sizeof(timebuffer));
  PRINT("%21s", timebuffer);
}

// This writes out a report about the run parameters and devices
// involved to stdout and json.  For MPI, this will use a collective
// to gather from each rank to the root.

// Root then consumes this output, printing raw lines for stdout and
// parsing them for JSON for proper formatting.

// Perhaps actually sending records around instead of formatted
// strings would be smarter/easier, but I chose to adapt what was
// already in place.
testResult_t writeDeviceReport(size_t *maxMem, int localRank, int proc, int totalProcs, int color, const char hostname[], const char *program_name) {
  PRINT("# nccl-tests version %s (%s) nccl-headers=%d nccl-library=%d\n",
        NCCL_TESTS_VERSION, NCCL_TESTS_GIT_VERSION, NCCL_VERSION_CODE, test_ncclVersion);
  PRINT("# Collective test starting: %s\n", program_name);
  PRINT("# nThread %d nGpus %d minBytes %ld maxBytes %ld step: %ld(%s) warmup iters: %d iters: %d agg iters: %d validation: %d graph: %d unalign: %d\n",
        nThreads, nGpus, minBytes, maxBytes,
        (stepFactor > 1)?stepFactor:stepBytes, (stepFactor > 1)?"factor":"bytes",
        warmup_iters, iters, agg_iters, datacheck, cudaGraphLaunches, unalign);
  if (blocking_coll == 1) PRINT("# Blocking Enabled: wait and barrier after each inner iteration (-m) \n");
  if (blocking_coll == 2) PRINT("# Blocking Enabled: wait after each inner iteration (-m), no barrier \n");
  if (blocking_coll == 3)
    PRINT("# Blocking Enabled: wait and barrier after each outer iteration (-n); "
          "time excludes barrier \n");
  if (per_iter_timing) {
    PRINT("# Per-Iteration Report: CUDA event timing; i_* uses max over process rows");
    if (per_iter_skip) PRINT("; summary skips first %d iterations", per_iter_skip);
    PRINT(" \n");
  }
  if (parallel_init) PRINT("# Parallel Init Enabled: threads call into NcclInitRank concurrently \n");
  PRINT("#\n");

  NCCL_TESTS_EXT(nccl_tests_ext_run_config(program_name, NCCL_TESTS_VERSION, NCCL_VERSION_CODE, test_ncclVersion,
                                           CUDART_VERSION, nThreads, nGpus, minBytes, maxBytes, stepBytes, stepFactor,
                                           warmup_iters, iters, agg_iters, datacheck, cudaGraphLaunches, blocking_coll,
                                           parallel_init));

  if(write_json) {
    jsonKey("config");
    jsonStartObject();
    jsonKey("nthreads");      jsonInt(nThreads);
    jsonKey("ngpus");         jsonInt(nGpus);
    jsonKey("minimum_bytes"); jsonSize_t(minBytes);
    jsonKey("maximum_bytes"); jsonSize_t(maxBytes);
    if(stepFactor > 1) {
      jsonKey("step_factor");   jsonSize_t(stepFactor);
    }
    else {
      jsonKey("step_bytes");  jsonSize_t(stepBytes);
    }

    jsonKey("warmup_iters");          jsonInt(warmup_iters);
    jsonKey("iterations");            jsonInt(iters);
    jsonKey("aggregated_iterations"); jsonInt(agg_iters);
    jsonKey("validation");            jsonInt(datacheck);
    jsonKey("graph");                 jsonInt(cudaGraphLaunches);
    jsonKey("blocking_collectives");  jsonInt(blocking_coll);
    jsonKey("per_iter_timing");     jsonBool(per_iter_timing);
    jsonKey("per_iter_skip");       jsonInt(per_iter_skip);
    jsonKey("parallel_init");         jsonBool(parallel_init);
  }

  PRINT("# Using devices\n");
  char line[MAX_LINE];
  int len = 0;
  const char* envstr = getenv("NCCL_TESTS_DEVICE");
  const int gpu0 = envstr ? atoi(envstr) : -1;
  int available_devices;
  char gpuSerial[NVML_DEVICE_SERIAL_BUFFER_SIZE];
#ifdef NCCL_TESTS_EXTENSION
  char extLine[EXT_LINE];
  int extLen = 0;
  extLine[0] = '\0';
  {
    char cpus[EXT_FIELD_LEN], cpuNodes[64], local[EXT_FIELD_LEN * 2] = {0};
    getProcessPlacement(cpus, sizeof(cpus), cpuNodes, sizeof(cpuNodes));
    NCCL_TESTS_EXT_ALWAYS(nccl_tests_ext_local_info(local, sizeof(local)));
    for (char *c = local; *c; c++) if (*c == '\n' || *c == '\r') *c = ' ';
    extLen += snprintf(extLine, EXT_LINE, "P %s %s %s\n", cpus, cpuNodes, local);
    if (extLen >= EXT_LINE) extLen = EXT_LINE - 1;
  }
#endif
  CUDACHECK(cudaGetDeviceCount(&available_devices));

  NvmlSession nvml;
  if (!nvml.ready) {
    fprintf(stderr, "Failed to initialize NVML; GPU serials will be reported as \"%s\".\n", UNKNOWN_SERIAL);
  }

  for (int i=0; i<nThreads*nGpus; i++) {
    const int cudaDev = (gpu0 != -1 ? gpu0 : localRank*nThreads*nGpus) + i;
    const int rank = proc*nThreads*nGpus+i;
    cudaDeviceProp prop;
    if (cudaDev >= available_devices) {
      fprintf(stderr, "Invalid number of GPUs: %d requested but only %d were found.\n",
              (gpu0 != -1 ? gpu0 : localRank*nThreads*nGpus) + nThreads*nGpus, available_devices);
      fprintf(stderr, "Please check the number of processes and GPUs per process.\n");
      return testNotImplemented;
    }
    CUDACHECK(cudaGetDeviceProperties(&prop, cudaDev));
    char pciBusId[NVML_DEVICE_PCI_BUS_ID_BUFFER_SIZE] = {0};
    if (!nvml.ready
        || cudaDeviceGetPCIBusId(pciBusId, sizeof(pciBusId), cudaDev) != cudaSuccess
        || getGPUSerial(nvml, pciBusId, gpuSerial) != 0) {
      snprintf(gpuSerial, sizeof(gpuSerial), "%s", UNKNOWN_SERIAL);
    }
    if (len < MAX_LINE) {
      len += snprintf(line+len, MAX_LINE-len, "#  Rank %2d Group %2d Pid %6d on %10s device %2d [%04x:%02x:%02x] %s#%s\n",
                      rank, color, ncclTestGetPid(), hostname, cudaDev, prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, prop.name, gpuSerial);
    }
#ifdef NCCL_TESTS_EXTENSION
    {
      char gpuUuid[NVML_DEVICE_UUID_V2_BUFFER_SIZE];
      char gpuVbios[NVML_DEVICE_VBIOS_VERSION_BUFFER_SIZE];
      if (!nvml.ready || pciBusId[0] == '\0'
          || getGPUString(nvml, nvml.getUuid, pciBusId, gpuUuid, sizeof(gpuUuid)) != 0) {
        snprintf(gpuUuid, sizeof(gpuUuid), "unknown");
      }
      if (!nvml.ready || pciBusId[0] == '\0'
          || getGPUString(nvml, nvml.getVbiosVersion, pciBusId, gpuVbios, sizeof(gpuVbios)) != 0) {
        snprintf(gpuVbios, sizeof(gpuVbios), "unknown");
      }
      for (char *c = gpuVbios; *c; c++) if (*c == ' ') *c = '_';
      int gpuNuma = pciBusId[0] != '\0' ? getPciNumaNode(pciBusId) : -1;
      if (extLen < EXT_LINE) {
        int w = snprintf(extLine+extLen, EXT_LINE-extLen, "D %d %s %s %d\n", cudaDev, gpuUuid, gpuVbios, gpuNuma);
        // A record that does not fit whole is dropped, so a cut-off record is never parsed.
        if (w > 0 && extLen + w < EXT_LINE) extLen += w; else extLine[extLen] = '\0';
      }
    }
#endif
    *maxMem = std::min(*maxMem, prop.totalGlobalMem);
  }

  if (len >= MAX_LINE) {
    strcpy(line+MAX_LINE-5, "...\n");
  }

#if MPI_SUPPORT
  char *lines = (proc == 0) ? (char *)malloc(totalProcs*MAX_LINE) : NULL;
  // Gather all output in rank order to root (0)
  MPI_Gather(line, MAX_LINE, MPI_BYTE, lines, MAX_LINE, MPI_BYTE, 0, MPI_COMM_WORLD);
#ifdef NCCL_TESTS_EXTENSION
  // Rank 0 needs its receive buffer before the gather. Without it every process skips the
  // gather together, and the extension gets the defaults for each device.
  char *extLines = (proc == 0) ? (char *)malloc((size_t)totalProcs*EXT_LINE) : NULL;
  int extLinesOk = (proc != 0 || extLines != NULL) ? 1 : 0;
  MPI_Bcast(&extLinesOk, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (extLinesOk) MPI_Gather(extLine, EXT_LINE, MPI_BYTE, extLines, EXT_LINE, MPI_BYTE, 0, MPI_COMM_WORLD);
#endif
  if (proc == 0) {
    if(write_json) {
      jsonKey("devices");
      jsonStartList();
    }
    for (int p = 0; p < totalProcs; p++) {
      PRINT("%s", lines+MAX_LINE*p);
      if(write_json || NCCL_TESTS_EXT_ENABLED) {
        // Each process's buffer is NUL-terminated within its MAX_LINE slot, so
        // the walk stops before reaching the next process's slot. A built-in
        // extension, if present, sees every record too.
        const char *cursor = lines + MAX_LINE*p;
        rankInfo_t rankinfo;
        int consumed;
#ifdef NCCL_TESTS_EXTENSION
        ExtProcessInfo extProc;
        ExtDeviceInfo extDev;
        const char *extEntries = extLines ? extLines + (size_t)EXT_LINE*p : nullptr;
        extParseProcess(extEntries, &extProc);
#endif
        while ((consumed = parseRankInfo(&rankinfo, cursor)) > 0) {
          if(write_json) jsonRankInfo(&rankinfo);
#ifdef NCCL_TESTS_EXTENSION
          extLookupDevice(extEntries, rankinfo.device, &extDev);
#endif
          NCCL_TESTS_EXT(nccl_tests_ext_device(rankinfo.rank, rankinfo.group, rankinfo.pid, rankinfo.hostname,
                                                 rankinfo.device, rankinfo.device_hex, rankinfo.devinfo, rankinfo.gpuSerial,
                                                 extDev.uuid, extDev.vbios, extDev.numaNode,
                                                 extProc.cpus, extProc.cpuNodes, extProc.local));
          cursor += consumed;
        }
      }
    }
    if(write_json) {
      jsonFinishList();
    }
    free(lines);
#ifdef NCCL_TESTS_EXTENSION
    free(extLines);
#endif
  }
  MPI_Allreduce(MPI_IN_PLACE, maxMem, 1, MPI_LONG, MPI_MIN, MPI_COMM_WORLD);
#else
  PRINT("%s", line);
  if(write_json) {
    jsonKey("devices");
    jsonStartList();
  }
  if(write_json || NCCL_TESTS_EXT_ENABLED) {
    // A built-in extension, if present, sees every record too.
    const char *cursor = line;
    rankInfo_t rankinfo;
    int consumed;
#ifdef NCCL_TESTS_EXTENSION
    ExtProcessInfo extProc;
    ExtDeviceInfo extDev;
    extParseProcess(extLine, &extProc);
#endif
    while ((consumed = parseRankInfo(&rankinfo, cursor)) > 0) {
      if(write_json) jsonRankInfo(&rankinfo);
#ifdef NCCL_TESTS_EXTENSION
      extLookupDevice(extLine, rankinfo.device, &extDev);
#endif
      NCCL_TESTS_EXT(nccl_tests_ext_device(rankinfo.rank, rankinfo.group, rankinfo.pid, rankinfo.hostname,
                                             rankinfo.device, rankinfo.device_hex, rankinfo.devinfo, rankinfo.gpuSerial,
                                             extDev.uuid, extDev.vbios, extDev.numaNode,
                                             extProc.cpus, extProc.cpuNodes, extProc.local));
      cursor += consumed;
    }
  }
  if(write_json) {
    jsonFinishList();
  }
#endif
  if(write_json) {
    jsonFinishObject();
  }

  return testSuccess;
}

// Write a result header to stdout/json.
// Json results object and contained table list are left open
void writeResultHeader(bool report_cputime, bool report_timestamps) {
  const char* tsLbl  = report_timestamps ? "timestamp" : "";
  const int tsPad = report_timestamps ? 21 : 0;
  const char* tsFmt = report_timestamps ? TIME_STRING_FORMAT : "";
  const char* timeStr = report_cputime ? "cputime" : "time";
  PRINT("#\n");
  if (per_iter_timing) {
    PRINT("# %10s  %12s  %8s  %6s  %6s              out-of-place (+ per-iteration)                                in-place (+ per-iteration)%*s",
          "", "", "", "", "", tsPad, "");
    if (tuning) {
      PRINT("%87s%44s", "tuning", "");
    }
    PRINT("\n");
    PRINT("# %10s  %12s  %8s  %6s  %6s  %7s  %6s  %6s  %6s  %7s  %7s  %7s  %7s  %7s  %6s  %6s  %6s  %7s  %7s  %7s  %7s%*s",
          "size", "count", "type", "redop", "root",
          timeStr, "algbw", "busbw", "#wrong", "i_min", "i_max", "i_p99", "i_cv%",
          timeStr, "algbw", "busbw", "#wrong", "i_min", "i_max", "i_p99", "i_cv%", tsPad, tsLbl);
    if (tuning) {
      PRINT("  %-4s  %-14s  %-8s  %-18s  %-8s  %-9s  %-6s  %-12s", "impl", "algo", "proto", "kernelVariant", "sync", "#channels", "#warps", "netChunkSize");
    }
    PRINT("\n");
    PRINT("# %10s  %12s  %8s  %6s  %6s  %7s  %6s  %6s  %6s  %7s  %7s  %7s  %7s  %7s  %6s  %6s  %6s  %7s  %7s  %7s  %7s%*s",
          "(B)", "(elements)", "", "", "",
          "(us)", "(GB/s)", "(GB/s)", "", "(us)", "(us)", "(us)", "(%)",
          "(us)", "(GB/s)", "(GB/s)", "", "(us)", "(us)", "(us)", "(%)", tsPad, tsFmt);
    if (tuning) {
      PRINT("  %-4s  %-14s  %-8s  %-18s  %-8s  %-9s  %-6s  %-12s", "", "", "", "", "", "", "", "");
    }
    PRINT("\n");
  } else {
    PRINT("# %10s  %12s  %8s  %6s  %6s           out-of-place                       in-place%*s",
          "", "", "", "", "", tsPad, "");
    if (tuning) {
      PRINT("%63s%44s", "tuning", "");
    }
    PRINT("\n");
    PRINT("# %10s  %12s  %8s  %6s  %6s  %7s  %6s  %6s  %6s  %7s  %6s  %6s  %6s%*s", "size", "count", "type", "redop", "root",
          timeStr, "algbw", "busbw", "#wrong", timeStr, "algbw", "busbw", "#wrong", tsPad, tsLbl);
    if (tuning) {
      PRINT("  %-4s  %-14s  %-8s  %-18s  %-8s  %-9s  %-6s  %-12s", "impl", "algo", "proto", "kernelVariant", "sync", "#channels", "#warps", "netChunkSize");
    }
    PRINT("\n");
    PRINT("# %10s  %12s  %8s  %6s  %6s  %7s  %6s  %6s  %6s  %7s  %6s  %6s  %6s%*s", "(B)", "(elements)", "", "", "",
          "(us)", "(GB/s)", "(GB/s)", "", "(us)", "(GB/s)", "(GB/s)", "", tsPad, tsFmt);
    if (tuning) {
      PRINT("  %-4s  %-14s  %-8s  %-18s  %-8s  %-9s  %-6s  %-12s", "", "", "", "", "", "", "", "");
    }
    PRINT("\n");
  }

  if(write_json) {
    jsonKey("results"); jsonStartList();
  }
}

// Write the footer for results to stdout/json.
// We close the table list and write out the summary items.
// Results object is left open for errors.
void writeResultFooter(const int errors[], const double bw[], double check_avg_bw, const char *program_name) {

  if(write_json) {
    jsonFinishList();
  }

  PRINT("# %-20s : %d %s\n", "Out of bounds values", errors[0], errors[0] ? "FAILED" : "OK");
  PRINT("# %-20s : %g %s\n", "Avg bus bandwidth", bw[0], check_avg_bw == -1 ? "" : (bw[0] < check_avg_bw*(0.9) ? "FAILED" : "OK"));
  PRINT("#\n");
  PRINT("# Collective test concluded: %s\n", program_name);

#ifdef NCCL_TESTS_EXTENSION
  // One id per run, shared by the JSON report and any built-in extension.
  char uuid[37];
  genUuidV4(uuid);
  NCCL_TESTS_EXT(nccl_tests_ext_footer(errors[0], bw[0], check_avg_bw, uuid));
#endif

  if(write_json) {
#ifndef NCCL_TESTS_EXTENSION
    char uuid[37];
    genUuidV4(uuid);
#endif
    jsonKey("out_of_bounds");
    jsonStartObject();
    jsonKey("count");      jsonInt(errors[0]);
    jsonKey("okay");       jsonBool(errors[0] == 0);
    jsonFinishObject();
    jsonKey("average_bus_bandwidth");
    jsonStartObject();
    jsonKey("bandwidth"); jsonDouble(bw[0]);
    jsonKey("okay");       check_avg_bw == -1 ? jsonStr("unchecked") : jsonBool(bw[0] >= check_avg_bw*(0.9));
    jsonFinishObject();
    jsonKey("collective"); jsonStr(program_name);
    jsonKey("uuid");       jsonStr(uuid);
  }
}

std::string getMemString(int64_t amountBytes) {
  double amount = static_cast<double>(amountBytes);
  std::string postfix = " B";
  if (abs(amount) >= 1024.0*1024.0*1024.0) {
    postfix = " GB";
    amount /= 1024.0 * 1024.0 * 1024.0;
  } else if (abs(amount) >= 1024.0*1024.0) {
    postfix = " MB";
    amount /= 1024.0 * 1024.0;
  } else if (abs(amount) >= 1024.0) {
    postfix = " KB";
    amount /= 1024.0;
  }
  int precision = 0;
  if (abs(amount) < 10.0) {
    precision = 2;
  } else if (abs(amount) < 100.0) {
    precision = 1;
  }
  std::stringstream ss;
  ss << std::fixed << std::setprecision(precision) << amount << postfix;
  return ss.str();
}

void writeMemInfo(memInfo_t* memInfos, int numMemInfos) {

  std::stringstream ss;
  uint64_t maxAmount = 0;
  for (int i = 0; i < numMemInfos; i++) {
    ss << memInfos[i].name << " "
      << getMemString(memInfos[i].amount)
      << " ";
    if (i < numMemInfos - 1) {
      ss << "| ";
    }
    maxAmount += memInfos[i].amount;
  }
  ss << "| Total  " << getMemString(maxAmount);
  PRINT("# %-20s : %s\n", "GPU memory usage", ss.str().c_str());
}

// Write out remaining errors to stdout/json.
void writeErrors() {
  const char *error = ncclGetLastError(NULL);
  NCCL_TESTS_EXT(nccl_tests_ext_error(error));
  if(error && strlen(error) > 0) {
    PRINT("# error: %s\n", error);
  } else {
    PRINT("\n");
  }
  if(write_json) {
    jsonKey("errors");
    jsonStartList();
    if(error) {
      jsonStr(error);
    }
    jsonFinishList();
  }
}

void finalizeFooter() {
  PRINT("#\n");
}

static int profilerContext;

static ncclResult_t ncclProfilerInit(void** ctx, uint64_t id, int* eMask, const char* name, int nodes, int ranks, int rank, ncclDebugLogger_t logfn) {
  *ctx = &profilerContext;
  *eMask = (ncclProfileColl | ncclProfileP2p | ncclProfileProxyOp | ncclProfileCeColl);
  return ncclSuccess;
}

static void ncclProfilerStartCollEvent(void** eHandle, uint64_t type, const char* implementation, const char* algo,
                                       const char* proto, const char* kernelVariant, uint8_t nChannels, uint8_t nWarps) {
  if (task.count.fetch_add(1, std::memory_order_relaxed) == 0) {
    task.type = type;
    task.coll.implementation = implementation;
    task.coll.algo = algo ? algo : "N/A";
    task.coll.proto = proto ? proto : "N/A";
    task.coll.kernelVariant = kernelVariant ? kernelVariant : "N/A";
    task.coll.nChannels = nChannels == 0 ? -1 : nChannels;
    task.coll.nWarps = nWarps;
  }
  *eHandle = &task;
}

static void ncclProfilerStartP2pEvent(void** eHandle, uint64_t type, uint8_t nChannels) {
  if (task.count.fetch_add(1, std::memory_order_relaxed) == 0) {
    task.type = type;
    task.p2p.nChannels = nChannels;
  }
  *eHandle = &task;
}

static void ncclProfilerStartCeEvent(void** eHandle, uint64_t type, const char* syncStrategy) {
  if (task.count.fetch_add(1, std::memory_order_relaxed) == 0) {
    task.type = type;
    task.ce.syncStrategy = syncStrategy ? syncStrategy : "N/A";
  }
  *eHandle = &task;
}

static void ncclProfilerStartProxyEvent(void** eHandle, uint64_t type, int chunkSize) {
  // The chunk size is the same for all channels, so capture it only once.
  if (proxy.count.fetch_add(1, std::memory_order_relaxed) == 0) {
    proxy.type = type;
    proxy.chunkSize = chunkSize;
  }
  *eHandle = &proxy;
}

template <typename EventDescr>
static ncclResult_t ncclProfilerStartEventCommon(void** eHandle, EventDescr* eDescr) {
  switch (eDescr->type) {
    case ncclProfileGroup:
      group.type = eDescr->type;
      group.count.fetch_add(1, std::memory_order_relaxed);
      *eHandle = &group;
      break;
    case ncclProfileP2p:
      ncclProfilerStartP2pEvent(eHandle, eDescr->type, eDescr->p2p.nChannels);
      break;
    case ncclProfileProxyOp:
      ncclProfilerStartProxyEvent(eHandle, eDescr->type, eDescr->proxyOp.chunkSize);
      break;
    default:;
  }
  return ncclSuccess;
}

static ncclResult_t ncclProfilerStartEvent_v5(void*, void** eHandle, ncclProfilerEventDescr_v5_t* eDescr) {
  if (eDescr->type == ncclProfileColl) {
    ncclProfilerStartCollEvent(eHandle, eDescr->type, "GEN", eDescr->coll.algo, eDescr->coll.proto, nullptr,
                               eDescr->coll.nChannels, eDescr->coll.nWarps);
    return ncclSuccess;
  }
  return ncclProfilerStartEventCommon(eHandle, eDescr);
}

static ncclResult_t ncclProfilerStartEvent_v6(void*, void** eHandle, ncclProfilerEventDescr_v6_t* eDescr) {
  if (eDescr->type == ncclProfileCeColl) {
    ncclProfilerStartCeEvent(eHandle, eDescr->type, eDescr->ceColl.syncStrategy);
    return ncclSuccess;
  }
  if (eDescr->type == ncclProfileColl) {
    ncclProfilerStartCollEvent(eHandle, eDescr->type, "GEN", eDescr->coll.algo, eDescr->coll.proto, nullptr,
                               eDescr->coll.nChannels, eDescr->coll.nWarps);
    return ncclSuccess;
  }
  return ncclProfilerStartEventCommon(eHandle, eDescr);
}

static ncclResult_t ncclProfilerStartEvent_v7(void*, void** eHandle, ncclProfilerEventDescr_v7_t* eDescr) {
  if (eDescr->type == ncclProfileColl) {
    const char* kernelVariant = eDescr->coll.isSymColl ? eDescr->coll.kernelVariant : nullptr;
    if (kernelVariant && eDescr->coll.func) {
      size_t len = strlen(eDescr->coll.func);
      if (strncmp(kernelVariant, eDescr->coll.func, len) == 0 && kernelVariant[len] == '_') kernelVariant += len + 1;
    }
    ncclProfilerStartCollEvent(eHandle, eDescr->type, eDescr->coll.isSymColl ? "SYM" : "GEN",
                               eDescr->coll.isSymColl ? "N/A" : eDescr->coll.algo,
                               eDescr->coll.isSymColl ? "N/A" : eDescr->coll.proto, kernelVariant,
                               eDescr->coll.nChannels, eDescr->coll.nWarps);
    return ncclSuccess;
  }
  if (eDescr->type == ncclProfileCeColl) {
    ncclProfilerStartCeEvent(eHandle, eDescr->type, eDescr->ceColl.syncStrategy);
    return ncclSuccess;
  }
  return ncclProfilerStartEventCommon(eHandle, eDescr);
}

static ncclResult_t ncclProfilerStopEvent(void* eHandle) {
  uint64_t type = *(uint64_t *)eHandle;
  switch (type) {
    case ncclProfileGroup: {
      struct groupEvent* e = (struct groupEvent *)eHandle;
      e->count.fetch_sub(1, std::memory_order_relaxed);
    } break;
    case ncclProfileColl:
    case ncclProfileP2p:
    case ncclProfileCeColl: {
      struct taskEvent* e = (struct taskEvent *)eHandle;
      if (e->count.fetch_sub(1, std::memory_order_relaxed) == 1)
        e->ready.store(true, std::memory_order_release);
    } break;
    case ncclProfileProxyOp: {
      struct proxyEvent* e = (struct proxyEvent *)eHandle;
      if (e->count.fetch_sub(1, std::memory_order_relaxed) == 1)
        e->ready.store(true, std::memory_order_release);
    } break;
    default:;
  }
  return ncclSuccess;
}

static ncclResult_t ncclProfilerRecordEventState_v5(void* eHandle, ncclProfilerEventState_v5_t eState, ncclProfilerEventStateArgs_v5_t* eStateArgs) {
  return ncclSuccess;
}

static ncclResult_t ncclProfilerRecordEventState_v6(void* eHandle, ncclProfilerEventState_v6_t eState, ncclProfilerEventStateArgs_v6_t* eStateArgs) {
  return ncclSuccess;
}

static ncclResult_t ncclProfilerRecordEventState_v7(void* eHandle, ncclProfilerEventState_v7_t eState, ncclProfilerEventStateArgs_v7_t* eStateArgs) {
  return ncclSuccess;
}

static ncclResult_t ncclProfilerFinalize(void* ctx) {
  return ncclSuccess;
}

// perftest exposes profiler interface to nccl
ncclProfiler_v5_t ncclProfiler_v5 = {
  /* .name = */ "perftest",
  /* .init = */ ncclProfilerInit,
  /* .startEvent = */ ncclProfilerStartEvent_v5,
  /* .stopEvent = */ ncclProfilerStopEvent,
  /* .recordEventState = */ ncclProfilerRecordEventState_v5,
  /* .finalize = */ ncclProfilerFinalize,
};

ncclProfiler_v6_t ncclProfiler_v6 = {
  /* .name = */ "perftest",
  /* .init = */ ncclProfilerInit,
  /* .startEvent = */ ncclProfilerStartEvent_v6,
  /* .stopEvent = */ ncclProfilerStopEvent,
  /* .recordEventState = */ ncclProfilerRecordEventState_v6,
  /* .finalize = */ ncclProfilerFinalize,
};

ncclProfiler_v7_t ncclProfiler_v7 = {
  /* .name = */ "perftest",
  /* .init = */ ncclProfilerInit,
  /* .startEvent = */ ncclProfilerStartEvent_v7,
  /* .stopEvent = */ ncclProfilerStopEvent,
  /* .recordEventState = */ ncclProfilerRecordEventState_v7,
  /* .finalize = */ ncclProfilerFinalize,
};
