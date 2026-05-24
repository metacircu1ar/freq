CXX := g++
CXXFLAGS ?= -O3

ifeq ($(shell uname -s),Darwin)
CXXFLAGS += -Dlseek64=lseek -DMAP_POPULATE=0
endif

all : bin/freq01cpp bin/freq02cpp bin/freq03cpp bin/freq04cpp bin/freq01rs bin/hack01cpp bin/freq01go bin/freq01scala.jar

clean:
	rm -f bin/freq01cpp bin/freq02cpp bin/freq03cpp bin/freq04cpp bin/freq01rs bin/hack01cpp bin/freq01go

bin/freq01cpp: src/freq01.cpp
	$(CXX) $(CXXFLAGS) -o bin/freq01cpp src/freq01.cpp

bin/freq02cpp: src/freq02.cpp
	$(CXX) $(CXXFLAGS) -o bin/freq02cpp src/freq02.cpp

bin/freq03cpp: src/freq03.cpp
	$(CXX) $(CXXFLAGS) -o bin/freq03cpp src/freq03.cpp

bin/freq04cpp: src/freq04.cpp
	$(CXX) $(CXXFLAGS) -std=c++11 -o bin/freq04cpp src/freq04.cpp

bin/hack01cpp: src/hack01.cpp
	$(CXX) $(CXXFLAGS) -o bin/hack01cpp src/hack01.cpp

bin/freq01rs: src/freq01.rs
	cd build/rust && cargo build --release
	cp junk/rust/release/freq01 bin/freq01rs

bin/freq01go: src/freq01.go
	go build -o bin/freq01go src/freq01.go

bin/freq01scala.jar: src/freq01.scala
	cd build/scala && sbt assembly
	cp junk/freq01scala.jar bin/
