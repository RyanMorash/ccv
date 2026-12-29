#!/usr/bin/env python3
"""Runs each test case in its own process: a crash costs one case, a hang costs one timeout, and a skip is not a pass.

run-cases.py                                  every *.tests that is built in this directory
run-cases.py sycl.gemm.tests cublas.tests     only these
run-cases.py -k "group norm" cudnn.tests      only the cases with this text in the name
run-cases.py -o results.tsv                   writes the result of each case
run-cases.py -b results.tsv                   compares with an earlier -o, and fails only for a case that passed there

ABSENT is a case that is in the source but not in the binary, such as the ones inside #ifdef HAVE_MPS. The exit code is 1 if a case
failed, crashed or timed out (with -b, if it passed before and doesn't now).
"""
import argparse, collections, concurrent.futures, os, re, struct, subprocess, sys

ALONE = ("sycl.runtime.tests",) # These fill the GPU memory and measure time, nothing else can run then.
HERE = os.path.dirname(os.path.abspath(__file__))
CASE = re.compile(r'^\s*\w+_CASE\(\s*"((?:[^"\\]|\\.)*)"', re.M) # TEST_CASE, and the macros that make one, such as PARITY_CASE.

def cases_of(name):
	with open(os.path.join(HERE, name + ".c"), encoding="utf-8", errors="replace") as f:
		source = f.read()
	return [re.sub(r"\\(.)", r"\1", m.group(1)) for m in CASE.finditer(source)]

def count_of(name):
	"""How many cases the binary has, in the same way as main() in case_main.h finds out. None if this is not a 64-bit ELF file."""
	with open(os.path.join(HERE, name), "rb") as f:
		header = f.read(64)
		if header[:6] != b"\x7fELF\x02\x01":
			return None
		offset, (size, count, names) = struct.unpack_from("<Q", header, 40)[0], struct.unpack_from("<3H", header, 58)
		f.seek(offset)
		sections = [struct.unpack_from("<I20xQQ", f.read(size)) for _ in range(count)]
		f.seek(sections[names][1])
		strings = f.read(sections[names][2])
	sizes = {strings[start:strings.index(b"\0", start)]: section_size for start, _, section_size in sections}
	return sizes.get(b"case_data", 0) // sizes[b"case_data_probe"] if b"case_data_probe" in sizes else None

def run(job):
	name, case, timeout = job
	try:
		# The binary runs every case that contains the text, hence, look for the result of the one that has exactly this name.
		p = subprocess.run([os.path.join(HERE, name), case], cwd=HERE, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
	except subprocess.TimeoutExpired:
		return name, case, "TIMEOUT", "after %d s" % timeout
	output = p.stdout.decode(errors="replace")
	results = [m.group(1) for m in re.finditer(r"\[(PASS|FAIL|SKIP)\] (.*?) *$", output, re.M) if m.group(2) == case.strip()]
	lines = [line.strip() for line in output.splitlines()]
	if not results:
		if p.returncode < 0:
			running = re.findall(r"\[RUN\] (.*?) \.\.\.", output)
			where = "in the case \"%s\" that has this text in its name too, " % running[-1] if running and running[-1] != case.strip() else ""
			return name, case, "CRASH", "%ssignal %d %s" % (where, -p.returncode, next((line for line in reversed(lines) if "ssert" in line or "rror" in line), ""))
		return name, case, "ABSENT", "not compiled in this configuration, or the binary is not up to date"
	result = "FAIL" if "FAIL" in results else "PASS" if "PASS" in results else "SKIP"
	detail = next((line for line in lines if line.startswith(("REQUIRE", "failed:"))), "") if result == "FAIL" else ""
	return name, case, result, detail

def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("tests", nargs="*", metavar="name.tests")
	parser.add_argument("-j", "--jobs", type=int, default=4)
	parser.add_argument("-t", "--timeout", type=int, default=300, help="seconds for one case")
	parser.add_argument("-k", "--match", default="", help="text in the name of the case")
	parser.add_argument("-o", "--output", help="TSV to write")
	parser.add_argument("-b", "--baseline", help="TSV from an earlier run")
	parser.add_argument("-v", "--verbose", action="store_true", help="list the skipped and absent cases too")
	args = parser.parse_args()
	names = [os.path.basename(name) for name in args.tests] or sorted(name for name in os.listdir(HERE) if name.endswith(".tests"))
	missing = [name for name in names if not os.path.exists(os.path.join(HERE, name))]
	if missing or not names:
		sys.exit("not built: " + (" ".join(missing) or "anything"))
	jobs = [(name, case, args.timeout) for name in names for case in cases_of(name) if args.match in case]
	with concurrent.futures.ThreadPoolExecutor(args.jobs) as executor:
		rows = list(executor.map(run, [job for job in jobs if job[0] not in ALONE]))
	rows += [run(job) for job in jobs if job[0] in ALONE]
	if args.output:
		with open(args.output, "w", encoding="utf-8") as f:
			f.write("test\tcase\tresult\tdetail\n")
			f.writelines("%s\t%s\t%s\t%s\n" % (name, case, result, detail.replace("\t", " ")) for name, case, result, detail in rows)
	quiet = ("PASS",) if args.verbose else ("PASS", "SKIP", "ABSENT")
	bad = [row for row in rows if row[2] not in ("PASS", "SKIP", "ABSENT")]
	table = collections.defaultdict(collections.Counter)
	for name, _, result, _ in rows:
		table[name][result] += 1
	for name in names:
		print("%-44s %s" % (name, "  ".join("%s %d" % (result, count) for result, count in sorted(table[name].items()))))
	for name, case, result, detail in rows:
		if result not in quiet:
			print("%s: %s: %s: %s" % (result, name, case, detail[:240]))
	print("total: " + (", ".join("%d %s" % (count, result) for result, count in sorted(collections.Counter(row[2] for row in rows).items())) or "no case"))
	for name in names if not args.match else ():
		listed, count = sum(table[name].values()) - table[name]["ABSENT"], count_of(name)
		if count is not None and count != listed:
			print("%s: the binary has %d cases, %d of them were run. The names of the others are made by a macro, or the binary is not up to date" % (name, count, listed))
	if args.baseline:
		with open(args.baseline, encoding="utf-8") as f:
			before = {tuple(line.split("\t")[:2]): line.split("\t")[2] for line in f.read().splitlines()[1:]}
		bad = [row for row in rows if row[2] != "PASS" and before.get(row[:2]) == "PASS"]
		for name, case, result, _ in bad:
			print("passed before: %s: %s: %s" % (result, name, case))
		print("new passes: %d, passed before and don't now: %d" % (sum(row[2] == "PASS" and before.get(row[:2]) != "PASS" for row in rows), len(bad)))
	sys.exit(1 if bad or not rows else 0)

if __name__ == "__main__":
	main()
